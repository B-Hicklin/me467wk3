import random
from typing import Tuple, Dict, List, Any
from collections import deque


class GreedyWarehouseAgent:
    """
    A greedy agent for the warehouse environment that navigates using Manhattan distance.

    The agent operates with the following strategy:
    1. Determines the current goal (pickup location if no item, dropoff if carrying item)
    2. Calculates Manhattan distance to the goal
    3. Selects the action that most reduces this distance
    4. Falls back to random valid moves if no progress is possible
    5. Detects and escapes potential loops by tracking recent positions

    This greedy approach is simple and efficient but may not find optimal paths
    in complex environments with obstacles.
    """

    def __init__(self, view_radius: int = 5, max_history: int = 10, escape_steps: int = 3):
        """
        Initialize the GreedyWarehouseAgent.

        Args:
            view_radius (int): The radius of the agent's local observation grid.
                The local grid will be a square of side length 2*view_radius + 1,
                with the agent at the center.
            max_history (int): Maximum number of recent positions to track
                for detecting loops in movement.
            escape_steps (int): Number of random steps to take when a loop
                is detected to break out of repetitive behavior.
        """
        self.view_radius = view_radius
        self.max_history = max_history
        self.escape_steps = escape_steps
        self.position_history: deque = deque(maxlen=max_history)
        self.escape_counter = 0

    def reset(self) -> None:
        """
        Reset the agent's internal state for a new episode.

        Clears the position history and resets the escape counter,
        preparing the agent for a fresh run.
        """
        self.position_history.clear()
        self.escape_counter = 0

    def _manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """
        Calculate the Manhattan distance between two grid positions.

        Manhattan distance is the sum of the absolute differences in x and y coordinates,
        representing the minimum number of orthogonal moves required to travel
        between positions in a grid without obstacles.

        Args:
            pos1: First position as (row, column)
            pos2: Second position as (row, column)

        Returns:
            The Manhattan distance as an integer
        """
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def _get_current_goal(self, observation: Dict[str, Any]) -> Tuple[int, int]:
        """
        Determine the agent's current navigation goal based on item status.

        If the agent is not carrying an item, the goal is the pickup location.
        If the agent is carrying an item, the goal is the dropoff location.

        Args:
            observation: Current environment observation containing item status
                and pickup/dropoff positions

        Returns:
            The target position as (row, column) tuple
        """
        has_item = observation["has_item"]
        if has_item:
            return observation["dropoff_pos"]
        else:
            return observation["pickup_pos"]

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
        center = self.view_radius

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

    def _is_in_recent_history(self, pos: Tuple[int, int]) -> bool:
        """
        Check if a position has been visited recently.

        Used for loop detection to prevent the agent from getting stuck
        in repetitive movement patterns.

        Args:
            pos: Position to check as (row, column)

        Returns:
            True if the position is in the recent history, False otherwise
        """
        return pos in self.position_history

    def act(self, observation: Dict[str, Any]) -> str:
        """
        Select the next action based on the current environment observation.

        The decision process follows this priority order:
        1. If in escape mode (detected loop), take random steps
        2. If at goal location, perform pickup/dropoff action
        3. Choose the move that minimizes Manhattan distance to goal
        4. Fall back to random valid moves if no progress possible

        Args:
            observation: Dictionary containing environment state including:
                - robot_pos: Current position (row, col)
                - has_item: Boolean indicating if carrying an item
                - pickup_pos: Pickup location (row, col)
                - dropoff_pos: Dropoff location (row, col)
                - local_grid: Local observation grid

        Returns:
            Action string: "N", "S", "E", "W", "WAIT", "PICK", or "DROP"
        """
        current_pos = observation["robot_pos"]
        has_item = observation["has_item"]

        # Update position history and check for loops
        # If current position was recently visited, enter escape mode
        if current_pos in self.position_history:
            self.escape_counter = self.escape_steps

        self.position_history.append(current_pos)

        # Escape mode: take random steps to break out of loops
        if self.escape_counter > 0:
            self.escape_counter -= 1
            valid_moves = self._get_valid_moves(observation)
            if valid_moves:
                return random.choice(valid_moves)
            else:
                return "WAIT"

        # Determine the current navigation target
        goal = self._get_current_goal(observation)

        # If at pickup location and don't have item, pick
        if not has_item and observation["pickup_pos"] == current_pos:
            return "PICK"

        # If at dropoff location and have item, drop
        if has_item and observation["dropoff_pos"] == current_pos:
            return "DROP"

        # Get available movement options
        valid_moves = self._get_valid_moves(observation)

        if not valid_moves:
            return "WAIT"

        # Compute current distance to goal
        current_distance = self._manhattan_distance(current_pos, goal)

        # Evaluate each move and find the one that reduces distance most
        best_move = None
        best_distance = current_distance

        for move in valid_moves:
            # Calculate position after making this move
            deltas = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
            dr, dc = deltas[move]
            next_pos = (current_pos[0] + dr, current_pos[1] + dc)

            # Compute distance from new position to goal
            next_distance = self._manhattan_distance(next_pos, goal)

            # Select move if it improves or maintains distance to goal
            if next_distance <= best_distance:
                best_distance = next_distance
                best_move = move

        # Execute the best move found
        if best_move is not None:
            return best_move

        # Final fallback: random valid move
        if valid_moves:
            return random.choice(valid_moves)

        return "WAIT"
