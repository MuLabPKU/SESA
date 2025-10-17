import random
import numpy as np
from contextlib import contextmanager
from omegaconf import OmegaConf
import dataclasses

@contextmanager
def all_seed(seed):
    random_state = random.getstate()
    np_random_state = np.random.get_state()

    try:
        random.seed(seed)
        np.random.seed(seed)
        yield
    finally:
        random.setstate(random_state)
        np.random.set_state(np_random_state)

def register_resolvers():
    try:
        OmegaConf.register_new_resolver("mul", lambda x, y: x * y)
        OmegaConf.register_new_resolver("int_div", lambda x, y: int(float(x) / float(y)))
        OmegaConf.register_new_resolver("not", lambda x: not x)
    except:
        pass # already registered



@dataclasses.dataclass
class GenerationsLogger:

    def log(self, loggers, samples, step, _type='val'):
        if 'wandb' in loggers:
            self.log_generations_to_wandb(samples, step, _type)
        if 'swanlab' in loggers:
            self.log_generations_to_swanlab(samples, step, _type)
        # if 'tensorboard' in loggers:
        #     self.log_generations_to_tensorboard(samples, step, _type)

    def log_generations_to_wandb(self, samples, step, _type='val'):
        """Log samples to wandb as a table"""
        import wandb

        # Create column names for all samples
        columns = ["step"] + sum([[f"input_{i+1}", f"output_{i+1}", f"score_{i+1}"] for i in range(len(samples))], [])

        if not hasattr(self, 'table'):
            # Initialize the table on first call
            self.table = wandb.Table(columns=columns)

        # Create a new table with same columns and existing data
        # Workaround for https://github.com/wandb/wandb/issues/2981#issuecomment-1997445737
        new_table = wandb.Table(columns=columns, data=self.table.data)

        # Add new row with all data
        row_data = []
        row_data.append(step)
        for sample in samples:
            row_data.extend(sample)

        new_table.add_data(*row_data)

        # Update reference and log
        wandb.log({f"{_type}/generations": new_table}, step=step)
        self.table = new_table

    def log_generations_to_swanlab(self, samples, step, _type='val'):
        """Log samples to swanlab as text"""
        import swanlab

        swanlab_text_list = []
        for i, sample in enumerate(samples):
            row_text = f"""
            input: {sample[0]}
            
            ---
            
            output: {sample[1]}
            
            ---
            
            score: {sample[2]}
            """
            swanlab_text_list.append(swanlab.Text(row_text, caption=f"sample {i+1}"))

        # Log to swanlab
        swanlab.log({f"{_type}/generations": swanlab_text_list}, step=step)

    def log_generations_to_tensorboard(self, samples, step, _type='val'):
        """Log samples to TensorBoard as an image table (Images tab).

        TensorBoard doesn't support tables natively; we render a compact table image using matplotlib
        to emulate a table with columns [Input, Output, Score] and one row per sample.
        """
        import os
        import textwrap
        import matplotlib.pyplot as plt
        from matplotlib.table import Table
        from torch.utils.tensorboard import SummaryWriter

        # Lazy-create a SummaryWriter that matches the default TB dir in Tracking
        if not hasattr(self, 'tb_writer'):
            tensorboard_dir = os.environ.get("TENSORBOARD_DIR", "tensorboard_log")
            os.makedirs(tensorboard_dir, exist_ok=True)
            self.tb_writer = SummaryWriter(tensorboard_dir)

        # Prepare table data
        headers = ["Input", "Output", "Score"]
        # Wrap long text to keep cells readable
        def wrap_text(t: str, width: int = 60, max_lines: int = 6):
            if t is None:
                t = ""
            lines = []
            for line in str(t).splitlines():
                lines.extend(textwrap.wrap(line, width=width) or [""])
            if len(lines) > max_lines:
                lines = lines[: max_lines - 1] + ["…"]
            return "\n".join(lines)

        rows = []
        for inp, out, score in samples:
            rows.append([wrap_text(inp), wrap_text(out), f"{score:.4f}" if isinstance(score, (int, float)) else str(score)])

        # Create a figure sized to number of rows (cap min/max for readability)
        n_rows = max(1, len(rows))
        col_widths = [0.5, 0.5, 0.15]
        fig_width = 16
        fig_height = min(24, max(4, 0.6 * n_rows))
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        ax.axis('off')

        # Build table
        table = Table(ax, bbox=[0, 0, 1, 1])
        # Column positions (normalized)
        total_w = sum(col_widths)
        x_pos = [0]
        for w in col_widths[:-1]:
            x_pos.append(x_pos[-1] + w / total_w)
        # Header row
        cell_h = 1 / (n_rows + 1)
        for j, header in enumerate(headers):
            cell = table.add_cell(0, j, width=col_widths[j] / total_w, height=cell_h)
            cell.get_text().set_text(header)
            cell.set_facecolor('#d9d9d9')
            cell.set_edgecolor('black')
        # Data rows
        for i, row in enumerate(rows, start=1):
            for j, val in enumerate(row):
                cell = table.add_cell(i, j, width=col_widths[j] / total_w, height=cell_h)
                cell.get_text().set_text(val)
                # Alternate row shading for readability
                if i % 2 == 0:
                    cell.set_facecolor('#f7f7f7')
                cell.set_edgecolor('black')
                cell.PAD = 0.02
        table.set_fontsize(10)
        ax.add_table(table)

        # Log figure
        tag = f"{_type}/generations"
        self.tb_writer.add_figure(tag, fig, global_step=step, close=True)
