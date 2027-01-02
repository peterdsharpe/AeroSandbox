import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
from typing import Callable, Literal
from aerosandbox.tools.string_formatting import eng_string
import seaborn as sns


def pie(
    values: np.ndarray | list[float],
    names: list[str],
    colors: np.ndarray | list[str] | None = None,
    label_format: Callable[[str, float, float], str] = lambda name,
    value,
    percentage: name,
    sort_by: np.ndarray | list[float] | Literal["values", "names", "colors"] | None = None,
    startangle: float = 0.0,
    center_text: str | None = None,
    x_labels: float = 1.25,
    y_max_labels: float = 1.3,
    arm_length=20,
    arm_radius=5,
) -> "matplotlib.axes.Axes":
    # TODO docs
    """
    Draw a "pretty" pie (donut) chart on the current axes, with labels connected by arms.

    Parameters
    ----------
    values : np.ndarray | list[float]
        The value (size) of each pie slice.
    names : list[str]
        The name of each pie slice. Must have the same length as `values`.
    colors : np.ndarray | list[str] | None
        The color of each pie slice. If None, a default color palette is used.
    label_format : Callable[[str, float, float], str]
        A function that maps the (name, value, percentage) of each slice to its label string.
        By default, labels each slice with its name.
    sort_by : np.ndarray | list[float] | str | None
        How to sort the pie slices. Either one of the strings "values", "names", or "colors",
        or an array of numbers corresponding to each pie slice, which will then be used for
        sorting. If None, keeps the given order.
    startangle : float
        The angle at which the first pie slice starts, in degrees [deg].
    center_text : str | None
        If given, text to display at the center of the pie.
    x_labels : float
        The x-location of the labels, relative to the pie radius.
    y_max_labels : float
        The maximum absolute y-location of the labels, relative to the pie radius.
    arm_length
        The length of the arms connecting labels to slices, used in the arrow connection style.
    arm_radius
        The corner radius of the arms connecting labels to slices, used in the arrow connection
        style.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on: the current ones.
    """
    ax = plt.gca()
    n_wedges = len(values)

    ### Check inputs
    if not len(names) == n_wedges:
        raise ValueError()  # TODO

    ### Sort by
    sort_by_error = ValueError(
        """Argument `sort_by` must be one of:\n
    * a string of "values", "names", or "colors"
    * an array of numbers corresponding to each pie slice, which will then be used for sorting
    """
    )

    if sort_by is None:
        sort_key = np.arange(n_wedges)
    elif isinstance(sort_by, str):
        if sort_by == "values":
            sort_key = values
        elif sort_by == "names":
            sort_key = names
        elif sort_by == "colors":
            if colors is None:
                raise ValueError('`sort_by="colors"` needs `colors`.')
            sort_key = colors  # this might not make sense, depending on
        else:
            raise sort_by_error
    else:
        sort_key = sort_by

    order = np.argsort(sort_key)
    names = np.array(names)[order].tolist()
    values = np.array(values)[order]

    if colors is None:
        # Set default colors
        colors = sns.color_palette("husl", n_colors=n_wedges)
    else:
        colors = np.array(colors)[order].tolist()

    ### Compute percentages
    values = np.array(values).astype(float)
    total = np.sum(values)
    percentages = 100 * values / total

    wedges, texts = ax.pie(
        x=values, colors=colors, startangle=startangle, wedgeprops=dict(width=0.3)
    )

    for w in wedges:
        w.theta_mid = (w.theta1 + w.theta2) / 2
        w.x_pie = np.cos(np.deg2rad(w.theta_mid))
        w.y_pie = np.sin(np.deg2rad(w.theta_mid))
        w.is_right = w.x_pie > 0

    left_wedges = [w for w in wedges if not w.is_right]
    right_wedges = [w for w in wedges if w.is_right]

    y_texts_left = y_max_labels * np.linspace(-1, 1, len(left_wedges))
    y_texts_right = y_max_labels * np.linspace(-1, 1, len(right_wedges))

    if len(left_wedges) == 1:
        y_texts_left = [w.y_pie for w in left_wedges]
    if len(right_wedges) == 1:
        y_texts_right = [w.y_pie for w in right_wedges]

    left_wedge_order = np.argsort([w.y_pie for w in left_wedges])
    for i, w in enumerate(np.array(left_wedges, "O")[left_wedge_order]):
        w.y_text = y_texts_left[i]

    right_wedge_order = np.argsort([w.y_pie for w in right_wedges])
    for i, w in enumerate(np.array(right_wedges, "O")[right_wedge_order]):
        w.y_text = y_texts_right[i]

    for i, w in enumerate(wedges):
        x_text = x_labels * np.sign(w.x_pie)
        ax.annotate(
            text=label_format(names[i], values[i], percentages[i]),
            xy=(w.x_pie, w.y_pie),
            xytext=(x_text, w.y_text),
            horizontalalignment="left" if w.is_right else "right",
            arrowprops=dict(
                arrowstyle="-",
                color="k",
                connectionstyle=f"arc,angleA={180 if w.is_right else 0},angleB={w.theta_mid},armA={arm_length},armB={arm_length},rad={arm_radius}",
                relpos=(0 if w.is_right else 1, 0.5),
            ),
            va="center",
        )

    if center_text is not None:
        plt.text(
            x=0,
            y=0,
            s=center_text,
            ha="center",
            va="center",
            fontsize=16,
        )

    return ax


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    data = {
        "USA": 336997624,
        "Mexico": 126705138,
        "Canada": 38115012,
        "Guatemala": 17608483,
        "Haiti": 11447569,
        "Cuba": 11256372,
        "Dominican Republic": 11117873,
        "Honduras": 10278345,
        "Nicaragua": 6850540,
        "El Salvador": 6314167,
        "Costa Rica": 5153957,
        "Panama": 4351267,
    }
    data["Other"] = 597678511 - np.sum(np.array(list(data.values())))

    fig, ax = plt.subplots(figsize=(9, 5))
    pie(
        values=list(data.values()),
        names=list(data.keys()),
        colors=["navy" if s in ["USA"] else "lightgray" for s in data.keys()],
        label_format=lambda name,
        value,
        percentage: f"{name}, {eng_string(value)} ({percentage:.0f}%)",
        startangle=40,
        center_text="Majority of North\nAmerica's Population\nlives in USA",
    )
    p.show_plot()

#     import pandas as pd
#     from io import StringIO
#
#     df = pd.read_csv(
#         StringIO("""\
# person,slices eaten,gender
# alice,9,woman
# bob,6,man
# charlie,5,man
# dan,8,man
# eve,7,woman
# frank,9,man
# grace,4,woman
# heidi,3,woman
# """)
#     )
#
#     fig, ax = plt.subplots(figsize=(8, 5))
#     pie(
#         values=df['slices eaten'],
#         names=df['person'],
#         colors=['blue' if g == 'man' else 'red' for g in df['gender']],
#         label_format=lambda n, v, p: f"{n.capitalize()}, {v:.0g} ({p:.0f}%)",
#         # sort_by=df[]
#     )
#     p.show_plot()
