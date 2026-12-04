class Dish:

    """
    Represents an incubator dish with 12 wells.

    It calculates the positions of the wells based on a given origin point.
    The origin is well 4. The wells are arranged in a specific order
    based on the manual layout.
    
    Args:
        origin_position (list): The origin point [x, y] of well 1 (nominal).
        spacing (float): The spacing between wells in mm.
    """
    
    def __init__(self, origin_well_position: list, spacing: float):

        self.origin_well_position = origin_well_position
        self.layout = [
            [2, 0], [1, 0], [3, 1], [2, 1],
            [1, 1], [0, 1], [3, 2], [2, 2],
            [1, 2], [0, 2], [2, 3], [1, 3]
        ]
        self.spacing = spacing
        self.origin_row, self.origin_col = self.layout[0] # Well number 1 in dish is origin
        self.well = self._calculate_positions()
        self.number_of_wells = len(self.layout)

    def _calculate_positions(self) -> list:
        """
        Calculates the absolute positions of the wells based on the origin.

        Returns:
            list: List of (x, y) positions for each well.
        """
        origin_x, origin_y = self.origin_well_position
        wells = []

        for row, col in self.layout:
            dx = col - self.origin_col
            dy = row - self.origin_row

            x = origin_x - dx * self.spacing
            y = origin_y + dy * self.spacing

            wells.append((x, y))

        return wells
    
    def calibrate_wells(self, new_origin: tuple) -> None:
        """
        Recalculates the positions of the wells based on a new origin and index.
        
        Args:
            new_origin (tuple): The new origin point [x, y] of well 1 (nominal).
        """
        self.origin_well_position = new_origin
        self.well = self._calculate_positions()