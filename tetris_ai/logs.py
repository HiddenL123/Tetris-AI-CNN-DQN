from torch.utils.tensorboard import SummaryWriter


class CustomTensorBoard:
    def __init__(self, log_dir='./logs', **kwargs):
        self.log_dir = log_dir
        self.writer = SummaryWriter(log_dir=log_dir)
    
    def log(self, step, stats: dict):
        """
        stats: dict with nested structure
        Example:
        stats = {
            'score': {'avg': 0.5, 'min': 0.0, 'max': 1.0},
            'q_value': {'avg': 0.3, 'min': 0.1, 'max': 0.7},
            'bellman': {'avg': 0.25, 'min': 0.05, 'max': 0.6},
            'epsilon': 0.1
        }
        """
        for category, values in stats.items():
            if isinstance(values, dict):
                # add_scalars opens a separate writer/thread/directory per series.
                # Use hierarchical tags in one event stream for all run metrics.
                for name, value in values.items():
                    if value is None:continue  # Undefined rates (no decided games).
                    self.writer.add_scalar(f"{category}/{name}", value, step)
            else:
                # Single scalar
                if values is not None:self.writer.add_scalar(category, values, step)
    
    def close(self):
        self.writer.close()
