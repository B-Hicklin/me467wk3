"""
Single-episode script for the warehouse environment.

Runs one full episode with the greedy agent, captures animation frames,
and displays the replay with metrics visualization.
"""

from warehouse_env import WarehouseEnv
from warehouse_agent_greedy import GreedyWarehouseAgent
from warehouse_vis import replay_animation


def main():
    """Run a single episode and replay the animation with metrics."""
    
    # Initialize environment with random position
    env = WarehouseEnv(view_radius=2)
    observation = env.reset(randomize=True)
    
    # Initialize agent
    agent = GreedyWarehouseAgent(view_radius=2) #this needs to stay as 2, I don't know why.
    agent.reset()
    
    # Episode collection
    frames = []
    metrics = {
        "rewards": [],
        "battery": [],
        "dist_pickup": [],
        "dist_dropoff": [],
    }
    
    total_reward = 0.0
    
    # Capture initial frame
    frames.append(env.render_grid())
    
    # Compute initial distances
    pickup_pos = observation["pickup_pos"]
    dropoff_pos = observation["dropoff_pos"]
    robot_pos = observation["robot_pos"]
    
    def manhattan_distance(pos1, pos2):
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    metrics["rewards"].append(0.0)
    metrics["battery"].append(observation["battery"])
    metrics["dist_pickup"].append(manhattan_distance(robot_pos, pickup_pos) if pickup_pos else 0)
    metrics["dist_dropoff"].append(manhattan_distance(robot_pos, dropoff_pos) if dropoff_pos else 0)
    
    # Step through the episode
    step = 0
    while True:
        # Get action from agent
        action = agent.act(observation)
        
        # Step environment
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step += 1
        
        # Capture frame and metrics
        frames.append(env.render_grid())
        metrics["rewards"].append(total_reward)
        metrics["battery"].append(observation["battery"])
        
        robot_pos = observation["robot_pos"]
        metrics["dist_pickup"].append(
            manhattan_distance(robot_pos, pickup_pos) if pickup_pos else 0
        )
        metrics["dist_dropoff"].append(
            manhattan_distance(robot_pos, dropoff_pos) if dropoff_pos else 0
        )
        
        # Check termination
        if terminated or truncated:
            break
    
    # Log episode summary
    final_battery = observation["battery"]
    episode_length = step
    
    print(f"\n{'='*50}")
    print(f"Episode Summary")
    print(f"{'='*50}")
    print(f"Total Reward:     {total_reward:.2f}")
    print(f"Final Battery:    {final_battery}")
    print(f"Episode Length:   {episode_length} steps")
    print(f"Task Completed:   {'Yes' if terminated else 'No'}")
    print(f"{'='*50}\n")
    
    # Replay animation with metrics
    print(f"Replaying animation with {len(frames)} frames...")
    replay_animation(frames, metrics=metrics, interval_ms=200, speed=1.0)


if __name__ == "__main__":
    main()
