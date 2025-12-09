# gui_run_project.py
"""
Tkinter GUI wrapper for the run_project.py simulator (embedded Matplotlib plots).
Place this file in the same folder as run_project.py and run:
    python gui_run_project.py
"""

import threading
import time
import datetime
import queue
import os
import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

# import your simulator and balancers from run_project.py (assumes file in same dir)
import run_project as rp

RESULT_DIR = os.path.join(os.getcwd(), "results")
PLOT_DIR = os.path.join(RESULT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

class SimulatorGUI:
    def __init__(self, root):
        self.root = root
        root.title("Dynamic Load Balancing Simulator — GUI")
        self._build_ui()
        self.sim_thread = None
        self.stop_event = threading.Event()
        self.log_queue = queue.Queue()
        self._after_poll()

    def _build_ui(self):
        frm = ttk.Frame(self.root, padding=10)
        frm.grid(row=0, column=0, sticky="nsew")

        # Left panel: controls
        control = ttk.LabelFrame(frm, text="Simulation Parameters", padding=8)
        control.grid(row=0, column=0, sticky="nw", padx=(0,10))

        row = 0
        ttk.Label(control, text="Algorithm:").grid(row=row, column=0, sticky="w")
        self.algo_var = tk.StringVar(value="CentralizedBalancer")
        algo_menu = ttk.Combobox(control, textvariable=self.algo_var, width=22, state="readonly")
        algo_menu['values'] = ("CentralizedBalancer", "WorkStealingBalancer", "DiffusionBalancer")
        algo_menu.grid(row=row, column=1, pady=2)
        row += 1

        def add_entry(label, default):
            nonlocal row
            ttk.Label(control, text=label).grid(row=row, column=0, sticky="w")
            ent = ttk.Entry(control, width=24)
            ent.insert(0, str(default))
            ent.grid(row=row, column=1, pady=2)
            row += 1
            return ent

        self.num_proc_ent = add_entry("Num processors", 8)
        self.arrival_ent = add_entry("Arrival rate (λ)", 1.5)
        self.tasksize_ent = add_entry("Mean task size", 10.0)
        self.runtime_ent = add_entry("Runtime (ticks)", 400)
        self.seed_ent = add_entry("Random seed (int or blank)", 42)
        self.update_int_ent = add_entry("Plot update interval (ticks)", 5)

        # Radio: assign policy
        ttk.Label(control, text="Assign policy:").grid(row=row, column=0, sticky="w")
        self.assign_var = tk.StringVar(value="random")
        ttk.Combobox(control, textvariable=self.assign_var, width=24, state="readonly",
                     values=("random", "least_loaded")).grid(row=row, column=1)
        row += 1

        # Buttons
        btn_frame = ttk.Frame(control)
        btn_frame.grid(row=row, column=0, columnspan=2, pady=(8,0))
        self.run_btn = ttk.Button(btn_frame, text="Run Simulation", command=self.start_sim)
        self.run_btn.grid(row=0, column=0, padx=4)
        self.stop_btn = ttk.Button(btn_frame, text="Stop", command=self.stop_sim, state="disabled")
        self.stop_btn.grid(row=0, column=1, padx=4)
        self.save_btn = ttk.Button(btn_frame, text="Save CSV / Plots", command=self.save_results, state="disabled")
        self.save_btn.grid(row=0, column=2, padx=4)

        # Center: Matplotlib figure
        plot_frame = ttk.LabelFrame(frm, text="Live Plots", padding=6)
        plot_frame.grid(row=0, column=1, sticky="nsew")
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(6,5))
        plt.tight_layout(pad=3.0)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Right: logs and status
        right = ttk.LabelFrame(frm, text="Logs / Status", padding=6)
        right.grid(row=0, column=2, sticky="nsew", padx=(10,0))
        self.log_text = tk.Text(right, width=48, height=22, state="disabled", wrap="none")
        self.log_text.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.status_var = tk.StringVar(value="Idle")
        ttk.Label(right, textvariable=self.status_var).pack(side=tk.BOTTOM, anchor="w", pady=(6,0))

        # Resize behavior
        self.root.columnconfigure(0, weight=1)
        frm.columnconfigure(1, weight=1)
        frm.columnconfigure(2, weight=0)

    def _log(self, *parts):
        s = " ".join(str(p) for p in parts)
        self.log_queue.put(s)

    def _after_poll(self):
        # drain log queue
        try:
            while True:
                s = self.log_queue.get_nowait()
                self.log_text.configure(state="normal")
                self.log_text.insert("end", s + "\n")
                self.log_text.see("end")
                self.log_text.configure(state="disabled")
        except queue.Empty:
            pass
        self.root.after(200, self._after_poll)

    def start_sim(self):
        if self.sim_thread and self.sim_thread.is_alive():
            messagebox.showinfo("Running", "Simulation already running")
            return
        # read params
        try:
            num_p = int(self.num_proc_ent.get())
            arrival = float(self.arrival_ent.get())
            tasksize = float(self.tasksize_ent.get())
            runtime = int(self.runtime_ent.get())
            upd_int = int(self.update_int_ent.get())
            seed_raw = self.seed_ent.get().strip()
            seed = int(seed_raw) if seed_raw != "" else None
            assign_policy = self.assign_var.get()
        except Exception as e:
            messagebox.showerror("Invalid input", f"Check parameters: {e}")
            return

        # choose algorithm object
        algo_name = self.algo_var.get()
        if algo_name == "CentralizedBalancer":
            algorithm = rp.CentralizedBalancer(poll_interval=10, migration_delay=2)
        elif algo_name == "WorkStealingBalancer":
            algorithm = rp.WorkStealingBalancer(steal_size_fraction=0.5, migration_delay=1)
        else:
            algorithm = rp.DiffusionBalancer(migration_delay=1)

        # create simulator instance (we will run tick-by-tick)
        self.sim = rp.Simulator(num_processors=num_p,
                                algorithm=algorithm,
                                arrival_rate=arrival,
                                mean_task_size=tasksize,
                                runtime=runtime,
                                seed=seed,
                                assign_policy=assign_policy,
                                arrival_process='poisson')
        # prepare plots
        self.ax1.clear(); self.ax2.clear()
        self.ax1.set_title("Throughput per tick (completed tasks)")
        self.ax1.set_xlabel("Tick")
        self.ax1.set_ylabel("Completed / tick")
        self.ax2.set_title("Load imbalance (stddev of loads)")
        self.ax2.set_xlabel("Tick")
        self.ax2.set_ylabel("Imbalance")
        self.canvas.draw()

        # thread control
        self.stop_event.clear()
        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.save_btn.configure(state="disabled")
        self.status_var.set("Running simulation...")
        self._log(f"Started: algo={algo_name} procs={num_p} arrival={arrival} mean_task={tasksize} runtime={runtime}")

        # run in background thread
        self.sim_thread = threading.Thread(target=self._run_loop, args=(runtime, upd_int, algo_name), daemon=True)
        self.sim_thread.start()

    def _run_loop(self, runtime, update_interval, algo_name):
        # tick-by-tick loop, update plots every update_interval
        for t in range(runtime):
            if self.stop_event.is_set():
                self._log("Simulation stopped by user at tick", t)
                break
            try:
                self.sim.tick(t)
            except Exception as e:
                self._log("Simulation error:", e)
                break

            # small sleep to make UI responsive (adjustable)
            time.sleep(0.001)

            if (t % update_interval) == 0:
                # schedule plot update on main thread
                self.root.after(1, self._update_plots)

                # log a short line
                completed = self.sim.metrics['throughput_per_tick'][-1] if self.sim.metrics['throughput_per_tick'] else 0
                imbalance = self.sim.metrics['imbalance_per_tick'][-1] if self.sim.metrics['imbalance_per_tick'] else 0.0
                self._log(f"tick={t} completed={completed} imbalance={imbalance:.3f}")

        # finished
        self.root.after(1, self._on_sim_finished, algo_name)

    def _update_plots(self):
        # defensive copies of lists
        tp = list(self.sim.metrics['throughput_per_tick'])
        imb = list(self.sim.metrics['imbalance_per_tick'])
        ticks = list(range(len(tp)))

        self.ax1.clear()
        self.ax1.plot(ticks, tp, linestyle='-', marker='.', markersize=3)
        self.ax1.set_title("Throughput per tick (completed tasks)")
        self.ax1.set_xlabel("Tick")
        self.ax1.set_ylabel("Completed / tick")

        self.ax2.clear()
        self.ax2.plot(ticks, imb, linestyle='-', marker='.', markersize=3)
        self.ax2.set_title("Load imbalance (stddev of loads)")
        self.ax2.set_xlabel("Tick")
        self.ax2.set_ylabel("Imbalance")

        self.fig.tight_layout()
        self.canvas.draw()

    def _on_sim_finished(self, algo_name):
        self.run_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.save_btn.configure(state="normal")
        self.status_var.set("Idle — finished")
        total_completed = self.sim.metrics['completed']
        avg_rt = (sum(self.sim.metrics['response_times']) / len(self.sim.metrics['response_times'])
                  if self.sim.metrics['response_times'] else float("nan"))
        total_mig = int(self.sim.metrics.get('migrations', 0))
        self._log(f"Finished. Completed={total_completed} AvgResponseTime={avg_rt:.3f} Migrations={total_mig}")
        # final plot update
        self._update_plots()

    def stop_sim(self):
        if self.sim_thread and self.sim_thread.is_alive():
            self.stop_event.set()
            self._log("Stop requested. Waiting for thread to finish...")
            # thread will end quickly; UI will re-enable buttons in _on_sim_finished or after loop
        else:
            self._log("No running simulation")

    def save_results(self):
        # save metrics to CSV and plots as PNG
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_name = os.path.join(RESULT_DIR, f"gui_results_{ts}.csv")
        # prepare summary row(s)
        df = self._build_results_df()
        df.to_csv(csv_name, index=False)
        self._log("Saved CSV:", csv_name)

        # save plots
        fname1 = os.path.join(PLOT_DIR, f"gui_throughput_{ts}.png")
        fname2 = os.path.join(PLOT_DIR, f"gui_imbalance_{ts}.png")
        # use the current figure to save combined or separate
        try:
            # save combined figure (two plots)
            self.fig.savefig(os.path.join(PLOT_DIR, f"gui_combined_{ts}.png"), bbox_inches='tight')
            self._log("Saved combined plot:", os.path.join(PLOT_DIR, f"gui_combined_{ts}.png"))
        except Exception as e:
            self._log("Could not save combined figure:", e)

        messagebox.showinfo("Saved", f"CSV and plots saved in\n{RESULT_DIR}\n{PLOT_DIR}")

    def _build_results_df(self):
        # Build a dataframe with per-tick metrics and summary
        per_tick = {
            "tick": list(range(len(self.sim.metrics['throughput_per_tick']))),
            "throughput": list(self.sim.metrics['throughput_per_tick']),
            "imbalance": list(self.sim.metrics['imbalance_per_tick'])
        }
        import pandas as pd
        df_ticks = pd.DataFrame(per_tick)
        # also append a summary row (separate DataFrame)
        summary = {
            "algorithm": type(self.sim.algorithm).__name__,
            "num_processors": self.sim.num_processors,
            "arrival_rate": self.sim.arrival_rate,
            "mean_task_size": self.sim.mean_task_size,
            "runtime": self.sim.runtime,
            "completed": self.sim.metrics['completed'],
            "avg_response_time": (sum(self.sim.metrics['response_times']) / len(self.sim.metrics['response_times'])
                                  if self.sim.metrics['response_times'] else float('nan')),
            "migrations": int(self.sim.metrics.get('migrations', 0))
        }
        df_summary = pd.DataFrame([summary])
        # combine by writing two CSV tables separated by blank line when saving
        # but here return df_summary (user wants quick CSV)
        # We'll return the summary only as typical experiment CSV
        return df_summary

def main():
    root = tk.Tk()
    app = SimulatorGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
