from datetime import datetime
import torch.cuda as tcuda
import time


# Time Recorder
class TimeRecorder():
    """
    Prints the start time of a run and the time of its training. On a GPU the
    training time is measured with CUDA events; on the CPU, with
    time.perf_counter.
    """
    def __init__(self):
        self.cuda = tcuda.is_available()

    def global_start(self):
        """
        Prints the current date and time.
        """
        global_time = datetime.now()
        global_time = global_time.strftime( "%c" )
        print( f"\n\t Global Start time: {global_time}" )

    def start_training(self):
        """
        Records the start of the training.
        """
        if self.cuda:
            self.start = tcuda.Event(enable_timing=True)
            self.end = tcuda.Event(enable_timing=True)
            self.start.record()
        else:
            self.start = time.perf_counter()

    def end_training(self):
        """
        Records the end of the training and prints the elapsed time in minutes.
        """
        if self.cuda:
            self.end.record()
            self.end.synchronize()
            minutes = self.start.elapsed_time(self.end)/6e4
        else:
            minutes = (time.perf_counter()-self.start)/60

        print( "\n\t\t\tTraining finished..." )
        print( "\t\t\tElapsed time: {:4.2f}".format(minutes) )
