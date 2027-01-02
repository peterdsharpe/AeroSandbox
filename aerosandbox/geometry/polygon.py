from aerosandbox._files import _to_write
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import ConcreteVectorizable
from aerosandbox.common import AeroSandboxObject
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import matplotlib.axes


class Polygon(AeroSandboxObject):
    """
    A 2D polygon, represented by a list of [x, y] coordinates.
    """

    def __init__(self, coordinates: np.ndarray):
        """
        Create a polygon object.

        Parameters
        ----------
        coordinates : np.ndarray
            An Nx2 NumPy ndarray of [x, y] coordinates for the polygon.
        """
        self.coordinates = np.array(coordinates)

    def __repr__(self):
        return f"Polygon ({self.n_points()} points)"

    def x(self) -> np.ndarray:
        """
        Return the x coordinates of the polygon.

        Equivalent to Polygon.coordinates[:,0].

        Returns
        -------
        np.ndarray
            X coordinates as a vector.
        """
        return self.coordinates[:, 0]

    def y(self) -> np.ndarray:
        """
        Return the y coordinates of the polygon.

        Equivalent to Polygon.coordinates[:,1].

        Returns
        -------
        np.ndarray
            Y coordinates as a vector.
        """
        return self.coordinates[:, 1]

    def n_points(self) -> int:
        """
        Return the number of points/vertices/coordinates of the polygon.

        Returns
        -------
        int
            The number of points/vertices/coordinates of the polygon.
        """
        try:
            return len(self.coordinates)
        except TypeError:
            try:
                return self.coordinates.shape[0]
            except AttributeError:
                return 0

    def scale(
        self,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> "Polygon":
        """
        Scale a Polygon about the origin.

        Parameters
        ----------
        scale_x : float
            Amount to scale in the x-direction.
        scale_y : float
            Amount to scale in the y-direction.

        Returns
        -------
        Polygon
            The scaled Polygon.
        """
        x = self.x() * np.adopt(scale_x)
        y = self.y() * np.adopt(scale_y)

        return Polygon(coordinates=np.stack((x, y), axis=1))

    def translate(
        self,
        translate_x: float = 0.0,
        translate_y: float = 0.0,
    ) -> "Polygon":
        """
        Translate a Polygon by a given amount.

        Parameters
        ----------
        translate_x : float
            Amount to translate in the x-direction.
        translate_y : float
            Amount to translate in the y-direction.

        Returns
        -------
        Polygon
            The translated Polygon.
        """
        x = self.x() + np.adopt(translate_x)
        y = self.y() + np.adopt(translate_y)

        return Polygon(coordinates=np.stack((x, y), axis=1))

    def rotate(
        self, angle: float, x_center: float = 0.0, y_center: float = 0.0
    ) -> "Polygon":
        """
        Rotate a Polygon counterclockwise by the specified amount, in radians.

        Rotates about the point (x_center, y_center), which is (0, 0) by default.

        Parameters
        ----------
        angle : float
            Angle to rotate, counterclockwise, in radians.
        x_center : float
            The x-coordinate of the center of rotation.
        y_center : float
            The y-coordinate of the center of rotation.

        Returns
        -------
        Polygon
            The rotated Polygon.
        """
        ### Translate
        translation = np.reshape(np.array([x_center, y_center]), (1, 2))
        coordinates = self.coordinates - translation

        ### Rotate
        rotation_matrix = np.rotation_matrix_2D(
            angle=angle,
        )
        coordinates = (rotation_matrix @ coordinates.T).T

        ### Translate
        coordinates = coordinates + translation

        return Polygon(coordinates=coordinates)

    def area(self) -> float:
        """
        Return the area of the polygon.

        Returns
        -------
        float
            The area of the polygon.
        """
        x = self.x()
        y = self.y()
        x_n = np.roll(x, -1)  # x_next, or x_i+1
        y_n = np.roll(y, -1)  # y_next, or y_i+1

        a = (
            x * y_n - x_n * y
        )  # a is the area of the triangle bounded by a given point, the next point, and the origin.

        A = 0.5 * np.sum(a)  # area

        return A

    def perimeter(self) -> float:
        """
        Return the perimeter of the polygon.

        The polygon is treated as closed (consistent with `area()`, `centroid()`, etc.),
        so the edge connecting the last point back to the first point is included. (If the
        coordinate list already repeats the first point at the end, this closing edge has
        zero length, so it makes no difference.)

        Returns
        -------
        float
            The perimeter of the polygon.
        """
        x = self.x()
        y = self.y()
        dx = np.roll(x, -1) - x  # Includes the closing edge (last point -> first point)
        dy = np.roll(y, -1) - y
        ds = (dx**2 + dy**2 + 1e-30) ** 0.5  # Its gradient is finite at zero, too

        return np.sum(ds)

    def centroid(self) -> np.ndarray:
        """
        Return the centroid of the polygon.

        Returns
        -------
        np.ndarray
            The centroid of the polygon, as a 1D np.ndarray of length 2.
        """
        x = self.x()
        y = self.y()
        x_n = np.roll(x, -1)  # x_next, or x_i+1
        y_n = np.roll(y, -1)  # y_next, or y_i+1

        a = (
            x * y_n - x_n * y
        )  # a is the area of the triangle bounded by a given point, the next point, and the origin.

        A = 0.5 * np.sum(a)  # area

        x_c = 1 / (6 * A) * np.sum(a * (x + x_n))
        y_c = 1 / (6 * A) * np.sum(a * (y + y_n))
        centroid = np.array([x_c, y_c])

        return centroid

    def Ixx(self):
        """
        Return the Ixx moment of inertia of the area, taken about the centroid.

        Returns
        -------
        float
            The Ixx moment of inertia, in the unit of the coordinates to the 4th power. If the points run clockwise, its sign is
            reversed.
        """
        x = self.x()
        y = self.y()
        x_n = np.roll(x, -1)  # x_next, or x_i+1
        y_n = np.roll(y, -1)  # y_next, or y_i+1

        a = (
            x * y_n - x_n * y
        )  # a is the area of the triangle bounded by a given point, the next point, and the origin.

        A = 0.5 * np.sum(a)  # area

        x_c = 1 / (6 * A) * np.sum(a * (x + x_n))
        y_c = 1 / (6 * A) * np.sum(a * (y + y_n))
        centroid = np.array([x_c, y_c])

        Ixx = 1 / 12 * np.sum(a * (y**2 + y * y_n + y_n**2))

        Iuu = Ixx - A * centroid[1] ** 2

        return Iuu

    def Iyy(self):
        """
        Return the Iyy moment of inertia of the area, taken about the centroid.

        Returns
        -------
        float
            The Iyy moment of inertia, in the unit of the coordinates to the 4th power. If the points run clockwise, its sign is
            reversed.
        """
        x = self.x()
        y = self.y()
        x_n = np.roll(x, -1)  # x_next, or x_i+1
        y_n = np.roll(y, -1)  # y_next, or y_i+1

        a = (
            x * y_n - x_n * y
        )  # a is the area of the triangle bounded by a given point, the next point, and the origin.

        A = 0.5 * np.sum(a)  # area

        x_c = 1 / (6 * A) * np.sum(a * (x + x_n))
        y_c = 1 / (6 * A) * np.sum(a * (y + y_n))
        centroid = np.array([x_c, y_c])

        Iyy = 1 / 12 * np.sum(a * (x**2 + x * x_n + x_n**2))

        Ivv = Iyy - A * centroid[0] ** 2

        return Ivv

    def Ixy(self):
        """
        Return the product of inertia of the area, taken about the centroid.

        Returns
        -------
        float
            The product of inertia, in the unit of the coordinates to the 4th power. If the points run clockwise, its sign is
            reversed.
        """
        x = self.x()
        y = self.y()
        x_n = np.roll(x, -1)  # x_next, or x_i+1
        y_n = np.roll(y, -1)  # y_next, or y_i+1

        a = (
            x * y_n - x_n * y
        )  # a is the area of the triangle bounded by a given point, the next point, and the origin.

        A = 0.5 * np.sum(a)  # area

        x_c = 1 / (6 * A) * np.sum(a * (x + x_n))
        y_c = 1 / (6 * A) * np.sum(a * (y + y_n))
        centroid = np.array([x_c, y_c])

        Ixy = 1 / 24 * np.sum(a * (x * y_n + 2 * x * y + 2 * x_n * y_n + x_n * y))

        Iuv = Ixy - A * centroid[0] * centroid[1]

        return Iuv

    def J(self):
        """
        Return the polar moment of inertia of the area, taken about the centroid.

        Returns
        -------
        float
            The polar moment of inertia, in the unit of the coordinates to the 4th power. If the points run clockwise, its sign is
            reversed.
        """
        return self.Ixx() + self.Iyy()

    def write_sldcrv(self, filepath: Path | str | None = None):
        """
        Write a .sldcrv (SolidWorks curve) file corresponding to this Polygon to a filepath.

        Parameters
        ----------
        filepath : Path | str | None
            A filepath (including the filename and .sldcrv extension) [string]. If None, this
            function returns the .sldcrv file as a string.

        Returns
        -------
        str
            The .sldcrv file contents, as a string. If `filepath` is not None, the file is
            also written to disk.
        """
        string = "\n".join(
            ["%f %f 0" % tuple(coordinate) for coordinate in self.coordinates]
        )

        if filepath is not None:
            with open(_to_write(filepath), "w+") as f:
                f.write(string)

        return string

    def contains_points(
        self,
        x: ConcreteVectorizable,
        y: ConcreteVectorizable,
    ) -> ConcreteVectorizable:
        """
        Return a boolean array of whether some (x, y) point(s) are contained within the Polygon.

        Note: This function is unfortunately not automatic-differentiable.

        Parameters
        ----------
        x : ConcreteVectorizable
            x-coordinate(s) of the query points.
        y : ConcreteVectorizable
            y-coordinate(s) of the query points.

        Returns
        -------
        ConcreteVectorizable
            A boolean array of the same size as x and y, with values corresponding to whether
            the points are inside the Polygon.
        """
        if np.is_symbolic([x, y]):
            raise TypeError(
                "`contains_points()` needs the values of the points, which are not known yet. It gives booleans, without "
                "derivatives, so give it numbers, such as `sol(x)` after a solve."
            )
        try:
            x, y = np.broadcast_arrays(np.get_value(x), np.get_value(y))  # Numbers: the result has no derivatives
        except ValueError as e:
            raise ValueError("Inputs x and y could not be broadcast together!") from e

        points = np.stack((x.reshape(-1), y.reshape(-1)), axis=1)

        from matplotlib.path import Path as MatplotlibPath

        contained = MatplotlibPath(vertices=self.coordinates).contains_points(points)
        contained = np.array(contained).reshape(x.shape)

        return contained

    def as_shapely_polygon(self):
        """
        Return a Shapely Polygon object representing this polygon.

        Shapely is a Python library for 2D geometry operations. While it is more powerful than
        this class (e.g., allows for union/intersection calculation between Polygons), it is
        not automatic-differentiable.

        Returns
        -------
        shapely.Polygon
            A shapely.Polygon object representing this polygon.
        """
        import shapely

        return shapely.Polygon(self.coordinates)

    def jaccard_similarity(self, other: "Polygon"):
        """
        Calculate the Jaccard similarity between this polygon and another polygon.

        Note: This function is unfortunately not automatic-differentiable.

        Parameters
        ----------
        other : "Polygon"
            The other polygon to compare to.

        Returns
        -------
        float
            The Jaccard similarity between this polygon and the other polygon.

            * 0 if the polygons are completely disjoint

            * 1 if the polygons are identical
        """
        p1 = self.as_shapely_polygon()
        p2 = other.as_shapely_polygon()
        intersection = p1.intersection(p2).area
        union = p1.area + p2.area - intersection
        similarity = intersection / union if union != 0 else 0
        return similarity

    def draw(self, set_equal=True, color=None, **kwargs) -> "matplotlib.axes.Axes":
        """
        Draw the Polygon on the current matplotlib axis.

        Parameters
        ----------
        set_equal
            Whether to set the aspect ratio of the plot to be equal.
        color
            The color to fill the Polygon with. If None, uses the next color in the current
            matplotlib color cycle.
        **kwargs
            Keyword arguments to pass to the matplotlib.pyplot.fill function.
            See: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.fill.html

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on: the current ones.
        """
        import matplotlib.pyplot as plt

        if color is None:
            color = plt.gca()._get_lines.get_next_color()  # ty: ignore[missing-attribute]  # The next color of lines, as 4.x: Matplotlib has no public way, and `fill()` takes that of patches

        plt.fill(self.x(), self.y(), color=color, alpha=0.5, **kwargs)

        if set_equal:
            plt.gca().set_aspect("equal", adjustable="box")
        return plt.gca()


if __name__ == "__main__":
    theta = np.linspace(0, 2 * np.pi, 1000)
    r = (
        np.sin(theta) * np.sqrt(np.abs(np.cos(theta))) / (np.sin(theta) + 7 / 5)
        - 2 * np.sin(theta)
        + 2
    )
    heart = Polygon(np.stack((r * np.cos(theta), r * np.sin(theta)), axis=1))

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    heart.draw()
    heart.scale(0.7, 0.7).translate(2, 1).rotate(np.radians(15)).draw()
    plt.show()
