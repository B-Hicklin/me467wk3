from warehouse_env import WarehouseEnv
from warehouse_agent_greedy import GreedyWarehouseAgent
from warehouse_agent_reflex import ReflexWarehouseAgent
import matplotlib.pyplot as plt
import os


def run_multiple_episodes(num_episodes=50):
    """
    Run multiple episodes for both greedy and reflex agents, collecting statistics.

    Args:
        num_episodes (int): Number of episodes to run for each agent.

    Returns:
        dict: Dictionary with results for each agent containing success_rate,
              episode_lengths, final_batteries, and total_rewards.
    """
    agents = {
        "greedy": GreedyWarehouseAgent(view_radius=2),
        "reflex": ReflexWarehouseAgent()
    }

    results = {}

    for agent_name, agent in agents.items():
        successes = 0
        episode_lengths = []
        final_batteries = []
        total_rewards = []

        for _ in range(num_episodes):
            env = WarehouseEnv(view_radius=2)
            observation = env.reset(randomize=True)
            agent.reset()

            total_reward = 0.0
            step = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = agent.act(observation)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                step += 1

            success = terminated
            successes += int(success)
            episode_lengths.append(step)
            final_batteries.append(observation["battery"])
            total_rewards.append(total_reward)

        success_rate = successes / num_episodes

        results[agent_name] = {
            "success_rate": success_rate,
            "episode_lengths": episode_lengths,
            "final_batteries": final_batteries,
            "total_rewards": total_rewards
        }

    return results


def create_analysis_figures(results):
    """
    Create analysis figures for each agent.

    For each agent, creates a figure with three subplots:
    1. Bar chart of success rate
    2. Box plot of episode lengths
    3. Histogram of final battery levels

    Args:
        results (dict): Results dictionary from run_multiple_episodes.
    """
    for agent_name, data in results.items():
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 1. Bar chart of success rate
        axes[0].bar([agent_name], [data["success_rate"]], color='skyblue')
        axes[0].set_title(f'Success Rate - {agent_name.capitalize()} Agent')
        axes[0].set_ylabel('Success Rate')
        axes[0].set_ylim(0, 1)
        axes[0].set_xticks([])  # Remove x ticks since only one bar

        # 2. Box plot of episode lengths
        axes[1].boxplot(data["episode_lengths"], patch_artist=True, boxprops=dict(facecolor='lightgreen'))
        axes[1].set_title(f'Episode Lengths - {agent_name.capitalize()} Agent')
        axes[1].set_ylabel('Steps')

        # 3. Histogram of final battery levels
        axes[2].hist(data["final_batteries"], bins=20, alpha=0.7, color='salmon', edgecolor='black')
        axes[2].set_title(f'Final Battery Levels - {agent_name.capitalize()} Agent')
        axes[2].set_xlabel('Battery Level')
        axes[2].set_ylabel('Frequency')

        plt.tight_layout()
        # Check for existing files and increment name if necessary
        base_name = f'{agent_name}_analysis'
        counter = 0
        tests_dir = os.path.join(os.path.dirname(__file__), '..', 'tests')
        while os.path.exists(os.path.join(tests_dir, f'{base_name}_{counter}.png' if counter > 0 else f'{base_name}.png')):
            counter += 1
        file_name = f'{base_name}_{counter}.png' if counter > 0 else f'{base_name}.png'
        plt.savefig(os.path.join(tests_dir, file_name), dpi=150, bbox_inches='tight')
        plt.close()


if __name__ == "__main__":
    print("Starting analysis...")
    # Run the analysis
    results = run_multiple_episodes(50)
    
    # Create figures
    create_analysis_figures(results)
    
    print("Figures saved.")
    
    # Print summary
    for agent_name, data in results.items():
        print(f"\n{agent_name.capitalize()} Agent Results:")
        print(f"Success Rate: {data['success_rate']:.2%}")
        print(f"Average Episode Length: {sum(data['episode_lengths']) / len(data['episode_lengths']):.1f}")
        print(f"Average Final Battery: {sum(data['final_batteries']) / len(data['final_batteries']):.1f}")
        print(f"Average Total Reward: {sum(data['total_rewards']) / len(data['total_rewards']):.2f}")