from typing import Dict, Any, Tuple, List
import random


class ReflexWarehouseAgent:
    """
    A simple reflex agent for the warehouse environment that uses condition-action rules.

    The agent reacts based on the current state without maintaining internal state
    (except for reset). Rules are based on:
    - Whether the robot is carrying an item
    - The relative direction to the current goal (pickup if not carrying, dropoff if carrying)
    - Whether the robot is at the goal position

    Rules:
    - If at pickup and not carrying: PICK
    - If at dropoff and carrying: DROP
    - Otherwise, move in the direction that directly reduces distance to the goal
      (north if goal is above, south if below, east if right, west if left)
    - If already at goal but conditions don't match (shouldn't happen), WAIT
    """

    def __init__(self):
        """
        Initialize the ReflexWarehouseAgent.

        No parameters needed as it's a simple reflex agent.
        """
        pass

    def reset(self) -> None:
        """
        Reset the agent's state for a new episode.

        Since it's a reflex agent with no internal state, this does nothing.
        """
        pass

    def _get_valid_moves(self, observation: Dict[str, Any]) -> List[str]:
        """
        Determine valid movement actions that don't immediately collide with walls.

        Examines the four cardinal directions (N, S, E, W) from the current position
        and returns those where the adjacent cell is not a wall ("#").

        Args:
            observation: Current environment observation containing the local grid

        Returns:
            List of valid action strings: ["N", "S", "E", "W"]
        """
        local_grid = observation["local_grid"]
        valid_moves = []

        # The agent is positioned at the center of the local observation grid
        center = len(local_grid) // 2  # Assuming square and odd size

        # Define the four cardinal directions and their grid deltas
        directions = {
            "N": (-1, 0),  # North: up (decrease row)
            "S": (1, 0),   # South: down (increase row)
            "W": (0, -1),  # West: left (decrease column)
            "E": (0, 1),   # East: right (increase column)
        }

        for direction, (dr, dc) in directions.items():
            # Calculate the coordinates of the neighboring cell
            neighbor_r = center + dr
            neighbor_c = center + dc

            # Check if the neighbor is within grid bounds
            if 0 <= neighbor_r < len(local_grid) and 0 <= neighbor_c < len(local_grid[0]):
                cell = local_grid[neighbor_r][neighbor_c]
                # Only allow moves to non-wall cells
                if cell != "#":
                    valid_moves.append(direction)

        return valid_moves

    def _get_direction_to_goal(self, current_pos: Tuple[int, int], goal_pos: Tuple[int, int]) -> str:
        """
        Determine the direct direction to move towards the goal.

        Args:
            current_pos: Current position (row, col)
            goal_pos: Goal position (row, col)

        Returns:
            Direction string: "N", "S", "E", "W", or None if at goal
        """
        dr = goal_pos[0] - current_pos[0]
        dc = goal_pos[1] - current_pos[1]

        if dr > 0:
            return "S"  # South: increase row
        elif dr < 0:
            return "N"  # North: decrease row
        elif dc > 0:
            return "E"  # East: increase col
        elif dc < 0:
            return "W"  # West: decrease col
        else:
            return None  # At goal

    def act(self, observation: Dict[str, Any]) -> str:
        """
        Select the next action based on condition-action rules.

        Rules are evaluated in order:
        1. If at pickup and not carrying item: PICK
        2. If at dropoff and carrying item: DROP
        3. Otherwise, move directly towards the current goal if valid, else random valid move

        Args:
            observation: Dictionary containing environment state

        Returns:
            Action string: "N", "S", "E", "W", "PICK", "DROP", or "WAIT"
        """
        current_pos = observation["robot_pos"]
        has_item = observation["has_item"]
        pickup_pos = observation["pickup_pos"]
        dropoff_pos = observation["dropoff_pos"]

        # Determine current goal
        goal_pos = dropoff_pos if has_item else pickup_pos

        # Rule 1: If at pickup and not carrying, pick up
        if not has_item and current_pos == pickup_pos:
            return "PICK"

        # Rule 2: If at dropoff and carrying, drop off
        if has_item and current_pos == dropoff_pos:
            return "DROP"

        # Rule 3: Move towards goal
        direction = self._get_direction_to_goal(current_pos, goal_pos)
        if direction:
            valid_moves = self._get_valid_moves(observation)
            if direction in valid_moves:
                return direction
            elif valid_moves:
                # If desired direction invalid, choose random valid move
                import random
                return random.choice(valid_moves)

        # Fallback: Wait
        return "WAIT"
