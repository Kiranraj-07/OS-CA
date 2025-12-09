# run_project.py
"""
Single-file Dynamic Load Balancing simulator with 3 algorithms.
Saves results_summary.csv and plots to results/ directory.

Dependencies:
    pip install numpy pandas matplotlib
Run:
    python run_project.py
"""
import os
import math
import random
import itertools
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------
# Task and Processor models
# ---------------------------
_task_id_counter = itertools.count()

class Task:
    def __init__(self, work, creation_time):
        self.id = next(_task_id_counter)
        self.total_work = work
        self.remaining = work
        self.creation_time = creation_time
        self.start_time = None
        self.completion_time = None
        self.migration_delay = 0
        self.migrations = 0

    def is_ready(self):
        return self.migration_delay <= 0

    def tick_migration(self):
        if self.migration_delay > 0:
            self.migration_delay -= 1

class Processor:
    def __init__(self, pid, speed=1.0):
        self.pid = pid
        self.speed = speed
        self.queue = deque()
        self.current = None
        self.completed_count = 0

    def enqueue(self, task):
        self.queue.append(task)

    def queue_load(self):
        total = 0.0
        if self.current:
            total += self.current.remaining
        for t in self.queue:
            total += t.remaining
        return total

    def queue_length(self):
        return (1 if self.current else 0) + len(self.queue)

# ---------------------------
# Balancer base + implementations
# ---------------------------
class LoadBalancer:
    def on_tick(self, sim, tick):
        pass

class CentralizedBalancer(LoadBalancer):
    def __init__(self, poll_interval=10, migration_delay=2, threshold=1.2):
        self.poll_interval = poll_interval
        self.migration_delay = migration_delay
        self.threshold = threshold

    def on_tick(self, sim, tick):
        if tick % self.poll_interval != 0:
            return
        loads = [p.queue_load() for p in sim.processors]
        if not loads:
            return
        avg = sum(loads) / len(loads)
        if avg == 0:
            return
        heavy = sorted([(i, loads[i]) for i in range(len(loads)) if loads[i] > self.threshold * avg],
                       key=lambda x: -x[1])
        light = sorted([(i, loads[i]) for i in range(len(loads)) if loads[i] < avg],
                       key=lambda x: x[1])
        for hi, _ in heavy:
            if not light:
                break
            li, _ = light[0]
            donor = sim.processors[hi]
            if donor.queue:
                # move last queued task (greedy)
                task = donor.queue.pop()
                task.migration_delay = self.migration_delay
                task.migrations += 1
                sim.processors[li].enqueue(task)
                sim.metrics['migrations'] += 1
                loads[hi] -= task.remaining
                loads[li] += task.remaining
                light = sorted([(i, loads[i]) for i, _ in light], key=lambda x: x[1])

class WorkStealingBalancer(LoadBalancer):
    def __init__(self, steal_size_fraction=0.5, migration_delay=1, max_tries=3):
        self.steal_size_fraction = steal_size_fraction
        self.migration_delay = migration_delay
        self.max_tries = max_tries

    def on_tick(self, sim, tick):
        n = len(sim.processors)
        for p in sim.processors:
            if p.current is None and not p.queue:
                tries = 0
                while tries < self.max_tries:
                    victim_idx = random.randrange(n)
                    victim = sim.processors[victim_idx]
                    if victim is p:
                        tries += 1
                        continue
                    if len(victim.queue) >= 2:
                        k = max(1, int(len(victim.queue) * self.steal_size_fraction))
                        stolen = []
                        for _ in range(k):
                            if victim.queue:
                                stolen.append(victim.queue.pop())
                        for t in reversed(stolen):
                            t.migration_delay = self.migration_delay
                            t.migrations += 1
                            p.enqueue(t)
                            sim.metrics['migrations'] += 1
                        break
                    tries += 1

class DiffusionBalancer(LoadBalancer):
    def __init__(self, migration_delay=1):
        self.migration_delay = migration_delay

    def neighbors(self, idx, n):
        return [ (idx - 1) % n, (idx + 1) % n ]

    def on_tick(self, sim, tick):
        n = len(sim.processors)
        loads = [p.queue_load() for p in sim.processors]
        transfers = []
        for i in range(n):
            for j in self.neighbors(i, n):
                diff = loads[i] - loads[j]
                if diff > 1.0:
                    amount = diff / 4.0
                    transfers.append((i, j, amount))
        for frm, to, amt in transfers:
            donor = sim.processors[frm]
            if donor.queue:
                moved = []
                acc = 0.0
                while donor.queue and acc < amt:
                    t = donor.queue.pop()
                    acc += t.remaining
                    moved.append(t)
                for t in moved:
                    t.migration_delay = self.migration_delay
                    t.migrations += 1
                    sim.processors[to].enqueue(t)
                    sim.metrics['migrations'] += 1

# ---------------------------
# Simulator core
# ---------------------------
class Simulator:
    def __init__(self, num_processors=4, algorithm=None, arrival_rate=1.0, mean_task_size=10.0,
                 runtime=500, hetero_speeds=None, seed=None, arrival_process='poisson',
                 assign_policy='random'):
        self.num_processors = num_processors
        self.algorithm = algorithm
        self.arrival_rate = arrival_rate
        self.mean_task_size = mean_task_size
        self.runtime = runtime
        self.assign_policy = assign_policy
        self.arrival_process = arrival_process
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        self.processors = []
        for i in range(num_processors):
            speed = hetero_speeds[i] if hetero_speeds and i < len(hetero_speeds) else 1.0
            self.processors.append(Processor(i, speed))
        self.metrics = {
            'completed': 0,
            'response_times': [],
            'migrations': 0,
            'throughput_per_tick': [],
            'imbalance_per_tick': []
        }
        self.time = 0
        self.completed_tasks = []

    def spawn_tasks(self, tick):
        if self.arrival_process == 'poisson':
            k = np.random.poisson(self.arrival_rate)
        else:
            k = int(round(self.arrival_rate))
        tasks = []
        for _ in range(k):
            work = max(0.1, np.random.exponential(scale=self.mean_task_size))
            tasks.append(Task(work=work, creation_time=tick))
        return tasks

    def assign_task(self, task):
        if self.assign_policy == 'random':
            idx = np.random.randint(0, self.num_processors)
        elif self.assign_policy == 'least_loaded':
            loads = [p.queue_load() for p in self.processors]
            idx = int(np.argmin(loads))
        else:
            idx = np.random.randint(0, self.num_processors)
        self.processors[idx].enqueue(task)

    def compute_imbalance(self):
        loads = [p.queue_load() for p in self.processors]
        if not loads:
            return 0.0
        avg = sum(loads) / len(loads)
        var = sum((x - avg) ** 2 for x in loads) / len(loads)
        return math.sqrt(var)

    def tick(self, tick):
        # spawn
        new_tasks = self.spawn_tasks(tick)
        for t in new_tasks:
            self.assign_task(t)
        # balancer step
        if self.algorithm:
            self.algorithm.on_tick(self, tick)
        # tick migration counters
        for p in self.processors:
            if p.current:
                p.current.tick_migration()
            for t in p.queue:
                t.tick_migration()
        # processors do work
        completed_this_tick = 0
        for p in self.processors:
            # start next ready task if no current
            if (p.current is None) and p.queue:
                # ensure front is ready
                if p.queue[0].is_ready():
                    p.current = p.queue.popleft()
                    if p.current.start_time is None:
                        p.current.start_time = self.time
            if p.current and p.current.is_ready():
                p.current.remaining -= p.speed
                if p.current.remaining <= 1e-8:
                    p.current.completion_time = self.time
                    rt = p.current.completion_time - p.current.creation_time
                    self.metrics['response_times'].append(rt)
                    self.metrics['completed'] += 1
                    self.completed_tasks.append(p.current)
                    p.completed_count += 1
                    p.current = None
                    completed_this_tick += 1
        self.metrics['throughput_per_tick'].append(completed_this_tick)
        self.metrics['imbalance_per_tick'].append(self.compute_imbalance())

    def run(self, until=None):
        until = until or self.runtime
        for t in range(until):
            self.time = t
            self.tick(t)
        return self.metrics

# ---------------------------
# Experiment runner and plotting
# ---------------------------
RESULT_DIR = os.path.join(os.getcwd(), "results")
PLOT_DIR = os.path.join(RESULT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

def run_single(algorithm, num_processors=8, arrival_rate=2.0, mean_task_size=10.0, runtime=400, seed=123):
    sim = Simulator(num_processors=num_processors,
                    algorithm=algorithm,
                    arrival_rate=arrival_rate,
                    mean_task_size=mean_task_size,
                    runtime=runtime,
                    seed=seed,
                    arrival_process='poisson',
                    assign_policy='random')
    metrics = sim.run(until=runtime)
    completed = metrics['completed']
    avg_rt = float(np.mean(metrics['response_times'])) if metrics['response_times'] else float('nan')
    avg_throughput = float(np.mean(metrics['throughput_per_tick']))
    avg_imbalance = float(np.mean(metrics['imbalance_per_tick']))
    migrations = int(metrics.get('migrations', 0))
    return {
        'algorithm': type(algorithm).__name__,
        'num_processors': num_processors,
        'arrival_rate': arrival_rate,
        'mean_task_size': mean_task_size,
        'runtime': runtime,
        'completed': completed,
        'avg_response_time': avg_rt,
        'avg_throughput_per_tick': avg_throughput,
        'avg_imbalance': avg_imbalance,
        'migrations': migrations
    }

def run_experiments_short():
    algos = [
        CentralizedBalancer(poll_interval=10, migration_delay=2),
        WorkStealingBalancer(steal_size_fraction=0.5, migration_delay=1),
        DiffusionBalancer(migration_delay=1)
    ]
    processors_list = [4, 8, 16]
    arrival_rates = [0.5, 1.5, 3.0]
    configs = []
    for num_p in processors_list:
        for arrival in arrival_rates:
            for algo in algos:
                cfg = run_single(algorithm=algo, num_processors=num_p, arrival_rate=arrival,
                                 mean_task_size=10.0, runtime=300, seed=42)
                configs.append(cfg)
                print("Done:", cfg['algorithm'], "P=", num_p, "arrival=", arrival)
    df = pd.DataFrame(configs)
    out_csv = os.path.join(RESULT_DIR, 'results_summary.csv')
    df.to_csv(out_csv, index=False)
    print("Saved results to", out_csv)
    plot_comparisons(df)
    return df

def plot_comparisons(df):
    metrics = ['avg_response_time', 'avg_throughput_per_tick', 'avg_imbalance', 'migrations']
    for metric in metrics:
        plt.figure(figsize=(7,4))
        for algo in df['algorithm'].unique():
            d = df[df['algorithm'] == algo]
            grouped = d.groupby('num_processors')[metric].mean().reset_index()
            plt.plot(grouped['num_processors'], grouped[metric], marker='o', label=algo)
        plt.xlabel('Num Processors')
        plt.ylabel(metric.replace('_',' ').title())
        plt.title(metric.replace('_',' ').title() + " vs Num Processors")
        plt.legend()
        plt.grid(True)
        fname = os.path.join(PLOT_DIR, f"{metric}_vs_processors.png")
        plt.savefig(fname, bbox_inches='tight')
        print("Saved plot:", fname)
    plt.close('all')

# ---------------------------
# Main: run experiments
# ---------------------------
if __name__ == "__main__":
    print("Running short experiment suite...")
    df = run_experiments_short()
    print("Experiment finished. Summary:")
    print(df.head())
