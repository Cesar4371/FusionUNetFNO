import torch
import gc

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# EPOCHS
# =============================================================================
def train_epoch(
        model,
        loader,
        optimizer,
        loss_fn,
    ):
    """
    Trains the model for one epoch.

    Parameters
    ----------
    model : torch.nn.Module
        Model, already on DEVICE.
    loader : torch.utils.data.DataLoader
        Training batches (x, y); y holds the P, S and N labels.
    optimizer : torch.optim.Optimizer
        Optimizer of the model.
    loss_fn : callable
        Loss function (pred, y).

    Returns
    -------
    float
        Mean loss over the batches.
    """
    model.train()
    total_loss = 0.0
    valid_batches = 0

    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        pred = model(x)
        # Labels are P, S, N; a model with 2 outputs uses only P and S
        loss = loss_fn(pred, y[:, :pred.shape[1]])
        loss.backward()
        optimizer.step()

        valid_batches += 1
        total_loss += loss.item()

    return total_loss / valid_batches


def test_epoch(
        model,
        loader,
        loss_fn,
    ):
    """
    Evaluates the model on one pass over the loader, without gradients.

    Parameters
    ----------
    model : torch.nn.Module
        Model, already on DEVICE.
    loader : torch.utils.data.DataLoader
        Batches (x, y); y holds the P, S and N labels.
    loss_fn : callable
        Loss function (pred, y).

    Returns
    -------
    float
        Mean loss over the batches.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0

    with torch.inference_mode():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            pred = model(x)
            loss = loss_fn(pred, y[:, :pred.shape[1]])

            total_loss += loss.item()
            n_batches += 1

    return total_loss / n_batches


# =============================================================================
# TRAINING
# =============================================================================
def train_model(
        model,
        train_loader,
        test_loader,
        loss_fn,
        optimizer,
        scheduler,
        epochs=50,
        f_eval=10,
        patience=3,
        min_delta=1e-5,
        size=0,
        file_n=0,
        logs='./logs/',
    ):
    """
    Trains the model with early stopping and returns it with its best weights
    (lowest validation loss), not the last ones.

    Epochs are counted 1..epochs. The validation loss is computed every
    `f_eval` epochs and at the last one; the scheduler and the early stopping
    step only then. Losses are written to <logs>train_loss_<size>_<file_n>.txt
    and <logs>test_loss_<size>_<file_n>.txt, and the best weights to
    <logs>best_model_<size>_<file_n>.pt.

    Parameters
    ----------
    model : torch.nn.Module
        Model, already on DEVICE.
    train_loader : torch.utils.data.DataLoader
        Training batches.
    test_loader : torch.utils.data.DataLoader
        Validation batches.
    loss_fn : callable
        Loss function (pred, y).
    optimizer : torch.optim.Optimizer
        Optimizer of the model.
    scheduler : torch.optim.lr_scheduler.ReduceLROnPlateau
        Stepped with the validation loss.
    epochs : int, optional
        Largest number of epochs. Default is 50.
    f_eval : int, optional
        Epochs between validations. Default is 10.
    patience : int, optional
        Validations without improvement before stopping. Default is 3.
    min_delta : float, optional
        Smallest decrease of the validation loss that counts as an
        improvement. Default is 1e-5.
    size : int or str, optional
        Run name, used in the file names. Default is 0.
    file_n : int, optional
        Seed or file index, used in the file names. Default is 0.
    logs : str, optional
        Folder of the loss and weight files, ending in "/". Default is "./logs/".

    Returns
    -------
    train_losses : list of float
        Training loss of each epoch.
    test_losses : list of float
        Validation loss of each validation.
    """
    train_losses = []
    test_losses = []

    # Start each run with empty loss files, so a rerun under the same
    # size/file_n doesn't append to an earlier run's curves
    for kind in ("train", "test"):
        open(f"{logs}{kind}_loss_{size}_{str(file_n)}.txt", "w").close()

    early_stopping = EarlyStopping(
        patience=patience,
        min_delta=min_delta,
        save_path=f"{logs}best_model_{size}_{file_n}.pt",
    )

    for epoch in range(1, epochs + 1):
        train_stats = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
        )
        train_losses.append(train_stats)

        name = f"{logs}train_loss_{size}_{str(file_n)}.txt"
        with open(name, "a") as file:
            file.write( f"{epoch} \t {train_stats:.6f}\n" )

        if ( epoch % f_eval != 0 and epoch != epochs ):
            continue

        test_loss = test_epoch(model, test_loader, loss_fn)
        test_losses.append(test_loss)

        name = f"{logs}test_loss_{size}_{str(file_n)}.txt"
        with open(name, "a") as file:
            file.write( f"{epoch} \t {test_loss:.6f}\n" )

        scheduler.step(test_loss)
        if early_stopping(test_loss, model):
            print(f"Early stopping at epoch {epoch}")
            break
        else:
            print(f"   Epoch {epoch:>2}: Train Loss = {train_stats:.6f}  |  Test Loss = {test_loss:.6f}")

    # Return the model with its best weights (lowest validation loss), not the last ones
    if early_stopping.best_loss < float("inf"):
        model.load_state_dict(torch.load(early_stopping.save_path, map_location="cpu"))
        print(f"Restored best weights: validation loss {early_stopping.best_loss:.6f}")

    gc.collect()
    torch.cuda.empty_cache()

    return train_losses, test_losses


# =============================================================================
# EARLY STOPPING
# =============================================================================
# Early Stopping
class EarlyStopping:
    """
    Stops the training after `patience` evaluations without improvement and
    saves the best weights.

    Parameters
    ----------
    patience : int, optional
        Number of evaluations without improvement before stopping. Default is 2.
    min_delta : float, optional
        Minimum decrease in validation loss to be considered an improvement.
        Default is 0.0.
    save_path : str or None, optional
        If provided, saves the best model weights. Default is None.
    """
    def __init__(self, patience=2, min_delta=0.0, save_path=None):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path

        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss, model=None):
        """
        Updates the counter with a new validation loss.

        Parameters
        ----------
        val_loss : float
            Validation loss.
        model : torch.nn.Module or None, optional
            Model whose weights are saved when the loss improves. Default is None.

        Returns
        -------
        bool
            True if the training should stop.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0

            if self.save_path is not None and model is not None:
                torch.save(model.state_dict(), self.save_path)

        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop
