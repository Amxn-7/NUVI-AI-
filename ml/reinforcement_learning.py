"""
=============================================================================
NUVI - Reinforcement Learning: 5x5 Grid World Q-Learning & Applications
=============================================================================
Academic Context (University ML Syllabus):
1. Reinforcement Learning (RL) Fundamentals:
   An Agent interacts with an Environment over discrete time steps:
   - State (s): Current position (row, col) of the agent in the 5x5 grid.
   - Action (a): Up, Down, Left, or Right.
   - Reward (r): +10 for reaching destination, -5 for hitting an obstacle,
     -1 for each normal movement step.
   - Policy (pi): Mapping from states to best actions: pi(s) = argmax_a Q(s, a).
   - Value Function V(s): Expected cumulative discounted reward: max_a Q(s, a).

2. Q-Learning (Off-Policy TD Control):
   Bellman Optimality Update:
   Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_{a'} Q(s', a') - Q(s, a)]
   Uses Epsilon-Greedy exploration to balance trying new moves (exploration)
   and using learned high-value moves (exploitation).
=============================================================================
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


ACTION_NAMES = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}
ACTION_DELTAS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
ACTION_ARROWS = {0: "^", 1: "v", 2: "<", 3: ">"}


class GridWorldEnv:
    """5x5 Grid World environment with one start, one goal, and obstacles."""

    def __init__(
        self,
        size: int = 5,
        start: Tuple[int, int] = (0, 0),
        goal: Tuple[int, int] = (4, 4),
        obstacles: Optional[List[Tuple[int, int]]] = None,
    ):
        self.size = size
        self.start = start
        self.goal = goal
        self.obstacles = set(obstacles or [(1, 1), (1, 3), (2, 1), (3, 0), (3, 3)])
        self.state = start

    @property
    def n_states(self) -> int:
        return self.size * self.size

    @property
    def n_actions(self) -> int:
        return 4

    def state_to_index(self, pos: Tuple[int, int]) -> int:
        return pos[0] * self.size + pos[1]

    def index_to_state(self, idx: int) -> Tuple[int, int]:
        return divmod(idx, self.size)

    def reset(self) -> Tuple[int, int]:
        self.state = self.start
        return self.state

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool, str]:
        """Executes one action and returns (next_state, reward, done, event)."""
        dr, dc = ACTION_DELTAS[action]
        nr, nc = self.state[0] + dr, self.state[1] + dc

        # Boundary check: stay in place with normal step penalty
        if not (0 <= nr < self.size and 0 <= nc < self.size):
            return self.state, -1.0, False, "wall"

        next_pos = (nr, nc)
        if next_pos in self.obstacles:
            # Obstacle collision: -5 penalty and bounce back to current cell
            return self.state, -5.0, False, "obstacle"

        self.state = next_pos
        if next_pos == self.goal:
            return next_pos, 10.0, True, "goal"

        return next_pos, -1.0, False, "move"

    def render_ascii(self, path: Optional[List[Tuple[int, int]]] = None) -> str:
        """Renders the 5x5 Grid World as an ASCII map."""
        path_set = set(path or [])
        rows = []
        for r in range(self.size):
            cells = []
            for c in range(self.size):
                pos = (r, c)
                if pos == self.start:
                    cells.append("S")
                elif pos == self.goal:
                    cells.append("G")
                elif pos in self.obstacles:
                    cells.append("X")
                elif pos in path_set:
                    cells.append("*")
                else:
                    cells.append(".")
            rows.append("  " + " ".join(cells))
        return "\n".join(rows)


class QLearningAgent:
    """Tabular Q-Learning agent with epsilon-greedy exploration."""

    def __init__(
        self,
        env: GridWorldEnv,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.985,
        seed: int = 42,
    ):
        self.env = env
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((env.n_states, env.n_actions), dtype=float)

    def select_action(self, state: Tuple[int, int], greedy: bool = False) -> int:
        s_idx = self.env.state_to_index(state)
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.env.n_actions))
        q_vals = self.q_table[s_idx]
        max_q = np.max(q_vals)
        best_actions = np.flatnonzero(np.isclose(q_vals, max_q))
        return int(self.rng.choice(best_actions))

    def update(self, state: Tuple[int, int], action: int, reward: float, next_state: Tuple[int, int], done: bool):
        s_idx = self.env.state_to_index(state)
        ns_idx = self.env.state_to_index(next_state)
        target = reward if done else (reward + self.gamma * float(np.max(self.q_table[ns_idx])))
        self.q_table[s_idx, action] += self.alpha * (target - self.q_table[s_idx, action])

    def get_policy(self) -> np.ndarray:
        """Returns greedy policy action indices shaped as (size, size)."""
        return np.argmax(self.q_table, axis=1).reshape(self.env.size, self.env.size)

    def get_value_function(self) -> np.ndarray:
        """Returns state value function V(s) = max_a Q(s, a) shaped as (size, size)."""
        return np.max(self.q_table, axis=1).reshape(self.env.size, self.env.size)

    def extract_learned_path(self, max_steps: int = 30) -> Tuple[List[Tuple[int, int]], bool]:
        """Follows the learned greedy policy from start to goal."""
        state = self.env.reset()
        path = [state]
        visited = {state}
        for _ in range(max_steps):
            action = self.select_action(state, greedy=True)
            next_state, _, done, _ = self.env.step(action)
            if next_state == state or next_state in visited:
                break
            path.append(next_state)
            visited.add(next_state)
            state = next_state
            if done:
                return path, True
        return path, state == self.env.goal


def _save_q_learning_plot(
    env: GridWorldEnv,
    value_grid: np.ndarray,
    policy_grid: np.ndarray,
    learned_path: List[Tuple[int, int]],
    episode_rewards: List[float],
    output_path: Path,
) -> str:
    """Generates a 2-panel Grid World policy/path map and episode reward curve."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(11, 4.8), dpi=120)
    FigureCanvasAgg(fig)

    # Panel 1: 5x5 Grid World with Value Function, Policy Arrows & Learned Path
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(value_grid, cmap="YlGn", origin="upper", alpha=0.65)
    for r in range(env.size):
        for c in range(env.size):
            pos = (r, c)
            if pos in env.obstacles:
                ax1.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#2c3e50", edgecolor="#1a252f"))
                ax1.text(c, r, "X", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
            elif pos == env.goal:
                ax1.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#27ae60", edgecolor="#1e8449", alpha=0.85))
                ax1.text(c, r, "GOAL\n(+10)", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            else:
                arrow = ACTION_ARROWS[int(policy_grid[r, c])]
                label = f"START\n{arrow}" if pos == env.start else arrow
                ax1.text(c, r, label, ha="center", va="center", color="#1b2631", fontsize=9.5, fontweight="bold")

    if len(learned_path) >= 2:
        xs = [p[1] for p in learned_path]
        ys = [p[0] for p in learned_path]
        ax1.plot(xs, ys, color="#e74c3c", linewidth=2.8, marker="o", markersize=6, label="Learned Path")
        ax1.legend(loc="upper right", fontsize=8)

    ax1.set_xticks(range(env.size))
    ax1.set_yticks(range(env.size))
    ax1.set_xticks(np.arange(-0.5, env.size, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, env.size, 1), minor=True)
    ax1.grid(which="minor", color="#7f8c8d", linestyle="-", linewidth=1)
    ax1.set_title("5x5 Grid World: Learned Policy & Path", fontsize=10.5, fontweight="bold")

    # Panel 2: Episode Rewards & Moving Average
    ax2 = fig.add_subplot(1, 2, 2)
    episodes_x = np.arange(1, len(episode_rewards) + 1)
    ax2.plot(episodes_x, episode_rewards, color="#95a5a6", alpha=0.55, linewidth=1, label="Episode Reward")
    window = min(20, max(2, len(episode_rewards) // 10))
    if len(episode_rewards) >= window:
        kernel = np.ones(window) / window
        moving_avg = np.convolve(episode_rewards, kernel, mode="valid")
        ax2.plot(
            episodes_x[window - 1:], moving_avg,
            color="#2980b9", linewidth=2.2, label=f"{window}-Episode Moving Avg",
        )
    ax2.set_title("Q-Learning Training Progress", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Episode", fontsize=9)
    ax2.set_ylabel("Total Episode Reward", fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    return str(output_path.resolve())


def run_q_learning_demo(
    episodes: int = 300,
    max_steps: int = 50,
    learning_rate: float = 0.15,
    discount_factor: float = 0.95,
    output_image: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Trains a Q-Learning agent in a 5x5 Grid World over multiple episodes,
    records training progress, extracts the optimal policy & path, and plots results.
    """
    base_dir = Path(__file__).parent.parent
    env = GridWorldEnv()
    agent = QLearningAgent(
        env,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        seed=seed,
    )

    episode_rewards: List[float] = []
    episode_steps: List[int] = []
    goal_reached_count = 0

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0.0
        steps = 0
        for _ in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1
            if done:
                goal_reached_count += 1
                break
        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)
        episode_rewards.append(total_reward)
        episode_steps.append(steps)

    learned_path, reached_goal = agent.extract_learned_path()
    policy_grid = agent.get_policy()
    value_grid = agent.get_value_function()

    plot_path = Path(output_image) if output_image else (base_dir / "output" / "q_learning_gridworld.png")
    saved_plot = _save_q_learning_plot(env, value_grid, policy_grid, learned_path, episode_rewards, plot_path)

    early_avg = float(np.mean(episode_rewards[: max(1, min(30, episodes // 5))]))
    late_avg = float(np.mean(episode_rewards[-max(1, min(30, episodes // 5)):]))

    lines = [
        "=== NUVI Reinforcement Learning: 5x5 Grid World Q-Learning ===",
        f"Episodes: {episodes} | alpha={learning_rate} | gamma={discount_factor} | Final epsilon={agent.epsilon:.3f}",
        f"Rewards: Goal=+10, Obstacle=-5, Step=-1 | Goals Reached: {goal_reached_count}/{episodes}",
        "",
        "Initial Grid (S=Start, G=Goal, X=Obstacle, .=Free):",
        env.render_ascii(),
        "",
        "Learned Optimal Path (* = agent trajectory):",
        env.render_ascii(path=learned_path),
        f"Path ({len(learned_path) - 1} steps, Goal Reached={reached_goal}): {' -> '.join(str(p) for p in learned_path)}",
        "",
        f"Training Progress: Early Avg Reward = {early_avg:.2f}  -->  Late Avg Reward = {late_avg:.2f}",
        f"Q-Table Shape: {agent.q_table.shape} | Visualization saved to: {saved_plot}",
    ]

    return {
        "episodes": episodes,
        "goal_reached_count": goal_reached_count,
        "reached_goal": reached_goal,
        "learned_path": learned_path,
        "q_table": agent.q_table,
        "policy_grid": policy_grid,
        "value_grid": value_grid,
        "episode_rewards": episode_rewards,
        "episode_steps": episode_steps,
        "early_avg_reward": early_avg,
        "late_avg_reward": late_avg,
        "plot_path": saved_plot,
        "report": "\n".join(lines),
    }


def get_rl_applications() -> str:
    """Returns educational explanations of Reinforcement Learning applications."""
    return (
        "=== Reinforcement Learning: Real-World Applications ===\n\n"
        "1. Robotics:\n"
        "   - How RL is used: Robots learn continuous motor control, grasping, walking, and\n"
        "     warehouse navigation through trial-and-error interaction in simulation or hardware.\n"
        "   - MDP Mapping: State = joint angles & sensor readings; Action = motor torques;\n"
        "     Reward = +progress toward target task, -energy/collisions.\n\n"
        "2. Gaming:\n"
        "   - How RL is used: Agents master complex strategic games (Chess, Go, Atari, Dota 2)\n"
        "     via self-play and long-term reward maximization without human-coded heuristics.\n"
        "   - MDP Mapping: State = board/screen pixels; Action = legal moves or controller inputs;\n"
        "     Reward = +game score or +1 win / -1 loss.\n\n"
        "3. Autonomous Vehicles:\n"
        "   - How RL is used: Self-driving planners learn lane merging, intersection negotiation,\n"
        "     speed control, and safe obstacle avoidance under dynamic traffic conditions.\n"
        "   - MDP Mapping: State = LiDAR/camera detections, speed, lane position; Action = steering,\n"
        "     acceleration, braking; Reward = +smooth progress, -traffic violations/collisions."
    )


if __name__ == "__main__":
    result = run_q_learning_demo()
    print(result["report"])
    print()
    print(get_rl_applications())
