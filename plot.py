import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec




#region PLOT

class DynamicPlotter:
    def __init__(self, layout=(1, 1), figsize=(10, 6)):
        """
        layout: tuple (rows, cols) defining the grid.
        """
        plt.ion()
        self.fig, self.axes = plt.subplots(layout[0], layout[1], figsize=figsize)
        
        if isinstance(self.axes, np.ndarray):
            self.axes = self.axes.flatten()
        else:
            self.axes = np.array([self.axes])
            
        self.plot_elements = {}
        plt.tight_layout()

        self.paused = False

    def setup_axis(self, ax_index, title="", xlabel="", ylabel="", x_lim=None, y_lim=None, is_log=False):
        ax = self.axes[ax_index]
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if x_lim: ax.set_xlim(x_lim)
        if y_lim: ax.set_ylim(y_lim)
        if is_log: ax.set_yscale('log')
        ax.grid(True, linestyle='--', alpha=0.6)
        return ax
    
    def set_window_position(self, x, y):
            """Sets the window position in pixels (x, y) from top-left."""
            backend = plt.get_backend()
            manager = self.fig.canvas.manager

            if backend == 'TkAgg':
                # Format is "+x+y"
                manager.window.wm_geometry(f"+{x}+{y}")
            elif backend in ['Qt5Agg', 'Qt4Agg']:
                manager.window.move(x, y)
            elif backend == 'WXAgg':
                manager.window.SetPosition((x, y))

    def set_window_size(self, width_px, height_px):
            """Sets the window size in pixels."""
            dpi = self.fig.dpi
            self.fig.set_size_inches(width_px / dpi, height_px / dpi)

    def add_element(self, name, ax_index, kind='line', **kwargs):
        ax = self.axes[ax_index]
        if kind == 'line':
            element, = ax.plot([], [], **kwargs)
        elif kind == 'scatter':
            element = ax.scatter([], [], **kwargs)
        
        self.plot_elements[name] = element
        ax.legend()

    def update_element(self, name, x, y, dynamic_lim=False):
            element = self.plot_elements[name]
            
            x_arr, y_arr = np.asarray(x), np.asarray(y)
            if x_arr.size == 0 or y_arr.size == 0: return
            if x_arr.shape != y_arr.shape: return

            is_scatter = hasattr(element, 'set_offsets')

            if is_scatter: element.set_offsets(np.c_[x_arr, y_arr])
            else: element.set_data(x_arr, y_arr)

            if dynamic_lim:
                ax = element.axes 
                if is_scatter or True:
                    # Manually calculate boundaries for Scatters
                    x_min, x_max = np.min(x_arr), np.max(x_arr)
                    y_min, y_max = np.min(y_arr), np.max(y_arr)
                    # Apply 5% buffer
                    x_pad = (x_max - x_min) * 0.05 if x_max != x_min else 1.0
                    y_pad = (y_max - y_min) * 0.05 if y_max != y_min else 1.0

                    ax.set_xlim(x_min - x_pad, x_max + x_pad)
                    ax.set_ylim(y_min - y_pad, y_max + y_pad)
                else:
                    ax.relim()
                    ax.autoscale_view()

    def add_text(self, name, ax_index, x, y, text="", **kwargs):
        """Adds a dynamic text element at (x, y) coordinates on a specific axis."""
        ax = self.axes[ax_index]
        # transform=ax.transAxes allows positioning relative to the box (0,0 to 1,1)
        # instead of data coordinates, which is better for fixed labels.
        if 'transform' not in kwargs:
            kwargs['transform'] = ax.transAxes
            
        element = ax.text(x, y, text, **kwargs)
        self.plot_elements[name] = element

    def update_text(self, name, text):
        """Updates the string content of a registered text element."""
        element = self.plot_elements[name]
        element.set_text(text)


    def add_image_grid(self, name, ax_index, grid_size=(4, 4), cmap='gray_r'):
        """
        Subdivides a single axis into a contained grid of images.
        """
        main_ax = self.axes[ax_index]
        main_ax.axis('off') # Hide the container axis
        
        # Create a nested grid within the space of the main_ax
        gs = GridSpecFromSubplotSpec(grid_size[0], grid_size[1], subplot_spec=main_ax.get_subplotspec())
        
        grid_handles = []
        for r in range(grid_size[0]):
            for c in range(grid_size[1]):
                inner_ax = self.fig.add_subplot(gs[r, c])
                inner_ax.axis('off')
                
                # Initialize with blank 28x28 (standard MNIST)
                img_handle = inner_ax.imshow(np.zeros((28, 28)), cmap=cmap)
                title_handle = inner_ax.set_title("", fontsize=8)
                
                grid_handles.append({
                    'image': img_handle,
                    'title': title_handle
                })
        
        self.plot_elements[name] = grid_handles

    def update_image_grid(self, name, images, titles=None, color_mask=None, colors=('green','red')):
        """
        images: list of 1D or 2D arrays.
        titles: list of strings to display.
        color_mask: list/array of booleans or ints (1 for colors[0], 0 for colors[1]).
        colors: tuple of two strings defining the color choices.
        """
        handles = self.plot_elements[name]
        
        for i, handle_set in enumerate(handles):
            if i >= len(images): break
            
            # 1. Update Image Data
            img_data = images[i]
            if img_data.ndim == 1:
                side = int(np.sqrt(img_data.size))
                img_data = img_data.reshape(side, side)
            handle_set['image'].set_data(img_data)
            handle_set['image'].set_clim(vmin=img_data.min(), vmax=img_data.max())
            
            # 2. Update Title and Color based on Mask
            if titles and i < len(titles):
                handle_set['title'].set_text(titles[i])
                
                if color_mask is not None and i < len(color_mask):
                    # If mask[i] is True/1 -> colors[0], else colors[1]
                    chosen_color = colors[0] if color_mask[i] else colors[1]
                    handle_set['title'].set_color(chosen_color)


    def refresh(self):
        for ax in self.axes:
            ax.relim()
            ax.autoscale_view()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def clear(self):
        """Wipes all registered elements clean"""
        for element in self.plot_elements.values():
            if isinstance(element, list): # Image Grid
                for sub in element:
                    curr_shape = sub['image'].get_array().shape
                    sub['image'].set_data(np.zeros(curr_shape))
                    sub['title'].set_text("")
            elif hasattr(element, 'set_offsets'): # Scatter
                element.set_offsets(np.empty((0, 2)))
            elif hasattr(element, 'set_data'): # Line
                element.set_data([], [])
            elif hasattr(element, 'set_text'): # Text
                element.set_text("")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def wait_for_user(self, *args):
        print("Click plot or press a key to continue...")
        self.paused = True
        try:
            if hasattr(self, 'cid'):
                self.deactivate_pause_onclick()
                plt.waitforbuttonpress()
                self.activate_pause_onclick()
            else: plt.waitforbuttonpress()
        except: pass
        self.paused = False

    def keep_open(self):
        plt.ioff()
        plt.show()

    def is_open(self): return plt.fignum_exists(self.fig.number)

    def activate_pause_onclick(self):
        self.cid = self.fig.canvas.mpl_connect('button_press_event', self.wait_for_user)

    def deactivate_pause_onclick(self):
        if hasattr(self, 'cid'):
            self.fig.canvas.mpl_disconnect(self.cid)
            del self.cid

    def check_events(self):
        if self.is_open():
            self.fig.canvas.flush_events()
            plt.pause(0.0001)