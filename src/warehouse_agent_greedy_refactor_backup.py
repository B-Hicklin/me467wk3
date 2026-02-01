import random
from typing import Tuple, Dict, List, Any
from collections import deque


class GreedyWarehouseAgent:
    """
    A greedy agent for the warehouse environment that:
    1. Computes Manhattan distance to its current goal
    2. Chooses the action that reduces distance
    3. Falls back to random valid moves if stuck
    4. Avoids loops by tracking recent positions
    """

    def __init__(self, view_radius: int = 5, max_history: int = 5, escape_steps: int = 3):
        """
        Initialize the agent.

        Args:
            view_radius: Radius of the agent's local observation
            max_history: Number of recent positions to track for loop detection
            escape_steps: Number of random steps to take when a loop is detected
        """
        self.view_radius = view_radius
        self.max_history = max_history
        self.escape_steps = escape_steps
        self.position_history: deque = deque(maxlen=max_history)
        self.escape_counter = 0

    def reset(self) -> None:
        """Reset the agent's internal state."""
        self.position_history.clear()
        self.escape_counter = 0

    def _manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Compute Manhattan distance between two positions."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def _get_current_goal(self, observation: Dict[str, Any]) -> Tuple[int, int]:
        """
        Determine the current goal based on whether the agent has an item.

        Returns:
            The goal position (pickup if no item, dropoff if has item)
        """
        has_item = observation["has_item"]
        if has_item:
            return observation["dropoff_pos"]
        else:
            return observation["pickup_pos"]

    def _get_valid_moves(self, observation: Dict[str, Any]) -> List[str]:
        """
        Get list of valid moves (those that don't immediately hit walls).

        Returns:
            List of valid action strings
        """
        local_grid = observation["local_grid"]
        valid_moves = []

        # The robot is at the center of the local grid
        center = self.view_radius

        # Check each cardinal direction
        directions = {
            "N": (-1, 0),
            "S": (1, 0),
            "W": (0, -1),
            "E": (0, 1),
        }

        for direction, (dr, dc) in directions.items():
            neighbor_r = center + dr
            neighbor_c = center + dc
            if 0 <= neighbor_r < len(local_grid) and 0 <= neighbor_c < len(local_grid[0]):
                cell = local_grid[neighbor_r][neighbor_c]
                if cell != "#":
                    valid_moves.append(direction)

        return valid_moves

    def _is_in_recent_history(self, pos: Tuple[int, int]) -> bool:
        """Check if position appears in recent history."""
        return pos in self.position_history

    def act(self, observation: Dict[str, Any]) -> str:
        """
        Choose an action based on the current observation.

        Args:
            observation: The environment observation dict

        Returns:
            An action string ("N", "E", "S", "W", "WAIT", "PICK", "DROP")
        """
        current_pos = observation["robot_pos"]
        has_item = observation["has_item"]

        # Track position history for loop detection
        if current_pos in self.position_history:
            self.escape_counter = self.escape_steps

        self.position_history.append(current_pos)

        # If in escape mode, take random steps
        if self.escape_counter > 0:
            self.escape_counter -= 1
            valid_moves = self._get_valid_moves(observation)
            if valid_moves:
                return random.choice(valid_moves)
            else:
                return "WAIT"

        # Determine current goal
        goal = self._get_current_goal(observation)

        # If at pickup location and don't have item, pick
        if not has_item and observation["pickup_pos"] == current_pos:
            return "PICK"

        # If at dropoff location and have item, drop
        if has_item and observation["dropoff_pos"] == current_pos:
            return "DROP"

        # Get valid moves
        valid_moves = self._get_valid_moves(observation)

        if not valid_moves:
            return "WAIT"

        # Compute current distance to goal
        current_distance = self._manhattan_distance(current_pos, goal)

        # Evaluate each move and find the one that reduces distance most
        best_move = None
        best_distance = current_distance

        for move in valid_moves:
            # Compute next position after this move
            deltas = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
            dr, dc = deltas[move]
            next_pos = (current_pos[0] + dr, current_pos[1] + dc)

            # Calculate distance from next position to goal
            next_distance = self._manhattan_distance(next_pos, goal)

            # Update best move if this one reduces or maintains distance
            if next_distance <= best_distance:
                best_distance = next_distance
                best_move = move

        # If we found a move that reduces distance, use it
        if best_move is not None:
            return best_move

        # Fallback: choose a random valid move
        if valid_moves:
            return random.choice(valid_moves)

        return "WAIT"
