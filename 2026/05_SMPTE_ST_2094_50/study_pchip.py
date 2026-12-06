#!/usr/bin/env python
# import standard libraries
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, writers
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# import third-party libraries
from sympy import Eq, collect, latex, solve, symbols, factor, Rational, together
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
from scipy.special import j1

# information
__author__ = 'Toru Yoshihara'
__copyright__ = 'Copyright (C) 2026 - Toru Yoshihara'
__license__ = 'New BSD License - https://opensource.org/licenses/BSD-3-Clause'
__maintainer__ = 'Toru Yoshihara'
__email__ = 'toru.ver.11 at-sign gmail.com'

__all__ = []


def study_cubic_hermite_polynominal_basic():
    """Solve the Hermite coefficients and print Python and LaTeX expressions.

    Returns
    -------
    None

    Notes
    -----
    The interval width is ``h = x_{i+1} - x_i``. The slopes ``m_i`` and
    ``m_{i+1}`` are derivatives with respect to x, so they are scaled by h
    in the equations for the normalized interpolation coordinate.
    Python output uses the valid identifiers ``y_ip1`` and ``m_ip1``
    for the endpoint values at i+1.

    Examples
    --------
    >>> study_cubic_hermite_polynominal_basic()  # doctest: +ELLIPSIS
    # Python
    C_3 = ...
    """
    y_i, y_ip1, m_i, m_ip1, h = symbols('y_i y_{i+1} m_i m_{i+1} h')
    c_3, c_2, c_1, c_0 = symbols('C_3 C_2 C_1 C_0')

    equations = [
        Eq(c_0, y_i),  # (13)
        Eq(c_3 + c_2 + c_1 + c_0, y_ip1),  # (14)
        Eq(c_1, m_i * h),  # (15)
        Eq(3 * c_3 + 2 * c_2 + c_1, m_ip1 * h),  # (16)
    ]
    coefficients = (c_3, c_2, c_1, c_0)
    solution = solve(equations, coefficients)

    python_names = dict(zip((y_ip1, m_ip1), symbols('y_ip1 m_ip1')))
    print('# Python')
    for coefficient in coefficients:
        print(f'{coefficient} = {solution[coefficient].xreplace(python_names)}')

    print('\nLaTeX:')
    for coefficient in coefficients:
        print(f'{latex(coefficient)} = {latex(solution[coefficient])}')


def study_cubic_hermite_polynominal_advance():
    """Collect the Hermite endpoint terms and print Python and LaTeX expressions.

    Returns
    -------
    None

    Notes
    -----
    The coefficients satisfy the same four equations as in
    ``study_cubic_hermite_polynominal_basic``. The expanded polynomial is
    collected with respect to ``y_i``, ``y_{i+1}``, ``h*m_i``, and
    ``h*m_{i+1}``.
    Python output assigns the expression to ``g`` and uses ``y_ip1``
    and ``m_ip1`` as identifiers for the endpoint values at i+1.

    Examples
    --------
    >>> study_cubic_hermite_polynominal_advance()  # doctest: +ELLIPSIS
    # Python
    g = ...
    """
    t, h = symbols('t h')
    y_i, y_ip1, m_i, m_ip1 = symbols('y_i y_{i+1} m_i m_{i+1}')
    c_3, c_2, c_1, c_0 = symbols('C_3 C_2 C_1 C_0')

    equations = [
        Eq(c_0, y_i),
        Eq(c_3 + c_2 + c_1 + c_0, y_ip1),
        Eq(c_1, m_i * h),
        Eq(3 * c_3 + 2 * c_2 + c_1, m_ip1 * h),
    ]
    solution = solve(equations, (c_3, c_2, c_1, c_0))
    g = c_3 * t**3 + c_2 * t**2 + c_1 * t + c_0
    g = g.subs(solution).expand()
    g = collect(g, [y_i, y_ip1, h * m_i, h * m_ip1])
    python_names = dict(zip((y_ip1, m_ip1), symbols('y_ip1 m_ip1')))
    print('# Python')
    print(f'g = {g.xreplace(python_names)}')
    print('\nLaTeX:')
    print(f'g(t) = {latex(g)}')


def study_cubic_hermite_polynominal():
    x, x_i, x_ip1, y_i, y_ip1, m_i, m_1p1, c_3, c_2, c_1, c_0 = symbols('x, x_i, x_{x+1}, y_i, y_{i+1}, m_i, m_{i+1}, c_3, c_2, c_1, c_0')
    h = x_ip1 - x_i
    t = (x - x_i) / h
    f = c_3 * (t ** 3) + c_2 * (t ** 2) + c_1 * t + c_0
    coef_0 = y_i
    coef_1 = h * m_i
    coef_2 = -3 * y_i + 3 * y_ip1 - 2 * h * m_i - h * m_1p1
    coef_3 = 2 * y_i - 2 * y_ip1 + h * m_i + h * m_1p1
    print(f.subs({c_0: coef_0, c_1: coef_1, c_2: coef_2, c_3: coef_3}))


def study_quadratic_function():
    t = symbols('t')

    eq1 = -6 * (t**2) + 6 * t
    eq2 = 3 * (t**2) -4 * t + 1
    eq3 = 3 * (t**2) - 2 * t
    eq4 = 3 * (t**2) - 4 * t + 1
    eq5 = 12 * (t**2) - 12 * t + 3

    print(factor(eq1))
    print(factor(eq2))
    print(factor(eq3))
    print(factor(eq4))
    print(factor(eq5))


def calc_harmonic_mean(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    numerator = 2 * x * y
    denominator = (x + y)

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator != 0,
    )


def plot_harmonic_mean():
    """Plot the harmonic and arithmetic means in the same 3D axes.

    Returns
    -------
    None

    Examples
    --------
    >>> plot_harmonic_mean()
    """
    samples = 51
    x = np.linspace(0, 1, samples)
    y = np.linspace(0, 1, samples)
    xx, yy = np.meshgrid(x, y)
    h_mean = calc_harmonic_mean(xx, yy)
    normal_mean = (xx + yy) / 2

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    surface = ax.plot_surface(
        xx, yy, h_mean, cmap="Blues", alpha=0.85, edgecolor="none"
    )
    ax.plot_wireframe(
        xx, yy, normal_mean, rstride=5, cstride=5,
        color="tab:orange", linewidth=1.0
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Mean")
    ax.set_title("Harmonic mean vs. arithmetic mean")
    ax.legend(handles=[
        Patch(facecolor="tab:blue", alpha=0.85, label="Harmonic mean"),
        Line2D([0], [0], color="tab:orange", label="Arithmetic mean"),
    ])
    fig.colorbar(surface, ax=ax, shrink=0.7, label="Harmonic mean")
    fig.tight_layout()
    plt.show()


def plot_marmonic_mean_diff():
    """Plot the difference between the arithmetic and harmonic means.

    Returns
    -------
    None

    Examples
    --------
    >>> plot_marmonic_mean_diff()
    """
    samples = 51
    x = np.linspace(0, 1, samples)
    y = np.linspace(0, 1, samples)
    xx, yy = np.meshgrid(x, y)
    h_mean = calc_harmonic_mean(xx, yy)
    normal_mean = (xx + yy) / 2
    mean_diff = normal_mean - h_mean

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    surface = ax.plot_surface(
        xx, yy, mean_diff, cmap="magma", edgecolor="none"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Arithmetic mean - harmonic mean")
    ax.set_title("Difference between arithmetic and harmonic means")
    fig.colorbar(
        surface, ax=ax, shrink=0.7,
        label="Arithmetic mean - harmonic mean"
    )
    fig.tight_layout()
    plt.show()


def plot_cubi_hermite_spline_explanation():
    """Plot the values and slopes used for cubic Hermite interpolation.

    Returns
    -------
    None

    Notes
    -----
    The displayed cubic has an inflection point inside the interpolation
    interval. Its endpoint slopes have opposite signs.

    Examples
    --------
    >>> plot_cubi_hermite_spline_explanation()
    """
    x_i = 1.0
    x_ip1 = 4.0

    def f(x):
        """Evaluate the cubic polynomial used in the illustration.

        Parameters
        ----------
        x : float or numpy.ndarray
            Coordinate at which to evaluate the polynomial.

        Returns
        -------
        float or numpy.ndarray
            Polynomial value at ``x``.

        Examples
        --------
        >>> f(1.0)
        1.3
        """
        t = (x - x_i) / (x_ip1 - x_i)
        return 1.3 - 2.0 * t + 8.0 * t**2 - 4.0 * t**3

    def derivative(x):
        """Evaluate the derivative of the illustrated polynomial.

        Parameters
        ----------
        x : float or numpy.ndarray
            Coordinate at which to evaluate the derivative.

        Returns
        -------
        float or numpy.ndarray
            Derivative value at ``x``.

        Examples
        --------
        >>> derivative(1.0)
        -0.6666666666666666
        """
        t = (x - x_i) / (x_ip1 - x_i)
        return (-2.0 + 16.0 * t - 12.0 * t**2) / (x_ip1 - x_i)

    y_i = f(x_i)
    y_ip1 = f(x_ip1)
    m_i = derivative(x_i)
    m_ip1 = derivative(x_ip1)

    x = np.linspace(0.45, 4.55, 401)
    x_interval = np.linspace(x_i, x_ip1, 301)
    tangent_width = 0.72
    tangent_i_x = np.array([x_i - tangent_width, x_i + tangent_width])
    tangent_ip1_x = np.array([
        x_ip1 - tangent_width, x_ip1 + tangent_width
    ])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(x, f(x), color="0.72", linewidth=1.6)
    ax.plot(
        x_interval, f(x_interval), color="tab:blue", linewidth=3.0
    )
    ax.plot(
        tangent_i_x, y_i + m_i * (tangent_i_x - x_i),
        color="tab:orange", linewidth=2.0
    )
    ax.plot(
        tangent_ip1_x, y_ip1 + m_ip1 * (tangent_ip1_x - x_ip1),
        color="tab:green", linewidth=2.0
    )
    ax.scatter(
        [x_i, x_ip1], [y_i, y_ip1], s=55, color="black", zorder=5
    )

    ax.vlines(
        [x_i, x_ip1], 0, [y_i, y_ip1],
        colors="0.55", linestyles="dashed", linewidth=1.0
    )
    ax.hlines(
        [y_i, y_ip1], 0, [x_i, x_ip1],
        colors="0.55", linestyles="dashed", linewidth=1.0
    )

    annotation_style = {
        'arrowprops': {'arrowstyle': "->", 'color': "0.25", 'linewidth': 1.0},
        'fontsize': 14,
        'fontweight': "bold",
        'fontfamily': "serif",
        'math_fontfamily': "cm",
    }
    ax.annotate(
        r"$\boldsymbol{m_i=f^\prime(x_i)<0}$",
        xy=(x_i, y_i), xytext=(1.55, 0.72),
        color="tab:orange", **annotation_style
    )
    ax.annotate(
        r"$\boldsymbol{m_{i+1}=f^\prime(x_{i+1})>0}$",
        xy=(x_ip1, y_ip1), xytext=(2.05, 3.85),
        color="tab:green", **annotation_style
    )

    ax.set_xlim(0, 4.8)
    ax.set_ylim(0, 4.25)
    ax.set_xticks([x_i, x_ip1], labels=[r"$x_i$", r"$x_{i+1}$"])
    ax.set_yticks([y_i, y_ip1], labels=[r"$y_i$", r"$y_{i+1}$"])
    for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick_label.set_fontfamily("serif")
        tick_label.set_math_fontfamily("cm")
    ax.tick_params(axis="both", labelsize=16)
    ax.set_xlabel(
        r"$x$", fontsize=18, fontfamily="serif", math_fontfamily="cm"
    )
    ax.set_ylabel(
        r"$y=f(x)$", fontsize=18, fontfamily="serif", math_fontfamily="cm"
    )
    ax.set_title("Quantities used in cubic Hermite interpolation")
    fig.tight_layout()
    plt.show()


def calculate_alpha_beta_plane(
        t: float,
        alpha_grid: np.ndarray,
        beta_grid: np.ndarray) -> np.ndarray:
    """Calculate the alpha-beta plane height for one value of ``t``.

    Parameters
    ----------
    t : float
        Interpolation parameter in the range from 0.0 to 1.0.
    alpha_grid : numpy.ndarray
        Alpha-coordinate samples.
    beta_grid : numpy.ndarray
        Beta-coordinate samples with the same shape as ``alpha_grid``.

    Returns
    -------
    numpy.ndarray
        Plane-height samples corresponding to the input coordinate grids.

    Examples
    --------
    >>> aa = np.array([[1.0]])
    >>> bb = np.array([[2.0]])
    >>> calculate_alpha_beta_plane(0.0, aa, bb)
    array([[1.]])
    """
    return (
        -6 * t**2 + 6 * t
        + (3 * t**2 - 4 * t + 1) * alpha_grid
        + (3 * t**2 - 2 * t) * beta_grid
    )


def plot_alpha_beta_plane(t=0.1, elev=20, azim=-120, roll=0):
    samples = 8
    alpha_min = 0.0
    alpha_max = 3.0
    beta_min = 0.0
    beta_max = 3.0
    a = np.linspace(alpha_min, alpha_max, samples)
    b = np.linspace(beta_min, beta_max, samples)
    aa, bb = np.meshgrid(a, b)
    ee = calculate_alpha_beta_plane(t, aa, bb)

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    # surface = ax.plot_surface(
    #     aa, bb, ee, cmap="magma", edgecolor="none"
    # )
    ax.plot_wireframe(aa, bb, ee)
    ax.view_init(elev=elev, azim=azim, roll=roll)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("e'(t)")
    ax.set_title("e'(t)")
    fig.tight_layout()
    plt.show()


def plot_alpha_beta_plane_animation(
        elev=25, azim=-120, roll=0,
        output_path="alpha_beta_plane_animation.mp4", fps=15):
    """Create an animation of the alpha-beta plane as ``t`` changes.

    Parameters
    ----------
    elev : float, optional
        Camera elevation angle in degrees.
    azim : float, optional
        Camera azimuth angle in degrees.
    roll : float, optional
        Camera roll angle in degrees.
    output_path : str or os.PathLike, optional
        Path of the MP4 file to create.
    fps : int, optional
        Number of frames per second in the output video.

    Returns
    -------
    None

    Notes
    -----
    FFmpeg must be available on the command search path. The animation contains
    31 equally spaced samples of ``t`` from 0.0 through 1.0, inclusive.

    Examples
    --------
    >>> plot_alpha_beta_plane_animation(output_path="alpha_beta_plane.mp4")
    """
    if fps <= 0:
        raise ValueError("fps must be greater than zero.")
    if not writers.is_available("ffmpeg"):
        raise RuntimeError(
            "FFmpeg was not found. Add ffmpeg to PATH before running this "
            "function."
        )

    num_of_frames = 61
    samples = 8
    t_values = np.linspace(0.0, 1.0, num_of_frames)
    alpha = np.linspace(0.0, 3.0, samples)
    beta = np.linspace(0.0, 3.0, samples)
    aa, bb = np.meshgrid(alpha, beta)

    planes = [
        calculate_alpha_beta_plane(t, aa, bb)
        for t in t_values
    ]
    z_min = min(np.min(plane) for plane in planes)
    z_max = max(np.max(plane) for plane in planes)
    z_margin = 0.05 * (z_max - z_min)

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    ax.set_xlim(alpha[0], alpha[-1])
    ax.set_ylim(beta[0], beta[-1])
    ax.set_zlim(z_min - z_margin, z_max + z_margin)
    ax.view_init(elev=elev, azim=azim, roll=roll)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\beta$")
    ax.set_zlabel("e'(t)")

    wireframe = [ax.plot_wireframe(aa, bb, planes[0])]
    title = ax.set_title(f"e'(t), t = {t_values[0]:.2f}")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))

    def update(frame_index):
        """Update the wireframe for one animation frame.

        Parameters
        ----------
        frame_index : int
            Index of the frame to draw.

        Returns
        -------
        tuple
            Updated Matplotlib artists.

        Examples
        --------
        >>> len(update(0))
        2
        """
        wireframe[0].remove()
        wireframe[0] = ax.plot_wireframe(
            aa, bb, planes[frame_index], color="tab:blue"
        )
        title.set_text(f"e'(t), t = {t_values[frame_index]:.2f}")
        return wireframe[0], title

    animation = FuncAnimation(
        fig, update, frames=num_of_frames, interval=1000 / fps, blit=False
    )
    writer = FFMpegWriter(
        fps=fps,
        codec="hevc",
        extra_args=["-pix_fmt", "yuv420p"],
    )
    animation.save(output_path, writer=writer, dpi=150)
    plt.close(fig)


def study_wighted_harmonic_mean():
    S1, S2, a, h1, h2 = symbols(r'S_1, S_2, \alpha, h_1, h_2')
    a = Rational(1, 3) * (1 + h2/(h1+h2))
    g = S1*S2/(a*S2 + (1-a)*S1)

    print(together(g))


def quadratic_hermite_spline_core(t, x_i0, x_i1, y_i0, y_i1, m_i0, m_i1):
    """Evaluate the cubic Hermite interpolant at normalized coordinates.

    Parameters
    ----------
    t : float or numpy.ndarray
        Normalized coordinate, with endpoints at zero and one.
    x_i0, x_i1 : float
        Endpoint coordinates in increasing order.
    y_i0, y_i1 : float
        Endpoint values.
    m_i0, m_i1 : float
        Endpoint derivatives with respect to x.

    Returns
    -------
    float or numpy.ndarray
        Interpolated values.

    Notes
    -----
    Despite the historical function name, this is a cubic interpolant.

    Examples
    --------
    >>> quadratic_hermite_spline_core(0.0, 2, 5, 1, 6, 1.5, -0.8)
    1.0
    """
    h = x_i1 - x_i0
    g = h*m_i0*(t**3 - 2*t**2 + t) + h*m_i1*(t**3 - t**2) + y_i0*(2*t**3 - 3*t**2 + 1) + y_i1*(-2*t**3 + 3*t**2)
    return g


def my_plot_quadratic_hermite_spline(
        x_i0=2, x_i1=5, y_i0=1, y_i1=6, m_i0=1.5, m_i1=-0.8,
        ax=None, normalized=False, **plot_kwargs):
    """Plot the Hermite interpolant between two endpoints.

    Parameters
    ----------
    x_i0, x_i1 : float, optional
        Endpoint coordinates in increasing order.
    y_i0, y_i1 : float, optional
        Endpoint values.
    m_i0, m_i1 : float, optional
        Endpoint derivatives with respect to x.
    ax : matplotlib.axes.Axes, optional
        Target axes. If omitted, create a figure and show it.
    normalized : bool, optional
        Plot against t instead of x.
    **plot_kwargs : dict
        Keyword arguments passed to the axes plot method.

    Returns
    -------
    None

    Examples
    --------
    >>> my_plot_quadratic_hermite_spline()
    """
    if x_i1 <= x_i0:
        raise ValueError('x_i1 must be greater than x_i0.')
    x = np.linspace(x_i0, x_i1, 1024)
    t = (x - x_i0) / (x_i1 - x_i0)
    y = quadratic_hermite_spline_core(t, x_i0, x_i1, y_i0, y_i1, m_i0, m_i1)
    show = ax is None
    if show:
        _, ax = plt.subplots()
    ax.plot(t if normalized else x, y, **plot_kwargs)
    if show:
        plt.show()


def plot_sample_cubic_hermite_tone_mapping():
    """Plot and save three views of the sample tone-mapping data.

    Returns
    -------
    None

    Notes
    -----
    Save PNG files in ``img_by_codex`` next to this script: the original
    points, the bad-slopes curve, and both interpolation curves. All three
    figures use the same full axis ranges.

    Examples
    --------
    >>> plot_sample_cubic_hermite_tone_mapping()
    """
    x = [0, 0.5, 0.75, 1.0]
    y = [0, 0.6, 0.775, 0.8]
    m = np.zeros_like(x)
    m[0] = (y[1]-y[0])/(x[1]-x[0])
    m[1] = m[0]
    m[3] = 0
    m[2] = (m[3] + m[1]) / 2
    print(m)

    intp_sample = 256
    t = np.linspace(0, 1, intp_sample)

    intp_y = np.zeros(intp_sample * (len(x) - 1))
    intp_x = np.zeros_like(intp_y)

    for idx in range(len(x)-1):
        intp_y_temp = quadratic_hermite_spline_core(t, x[idx], x[idx+1], y[idx], y[idx+1], m[idx], m[idx+1])
        intp_y[intp_sample*idx:intp_sample*(idx+1)] = intp_y_temp
        intp_x[intp_sample*idx:intp_sample*(idx+1)] = np.linspace(x[idx], x[idx+1], intp_sample)

    # PCHIP
    pchip = PchipInterpolator(x[1:], y[1:])
    x_pchip = np.linspace(x[1], x[-1], 1024)
    y_pchip = pchip(x_pchip)

    output_dir = os.path.join(os.path.dirname(__file__), 'img_by_codex')
    os.makedirs(output_dir, exist_ok=True)
    views = [
        ('01_tone_mapping_original_points.png', False, False),
        ('02_tone_mapping_bad_slopes.png', True, False),
        ('03_tone_mapping_bad_and_good_slopes.png', True, True),
    ]
    for filename, interpolate, show_good_slopes in views:
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_facecolor((0.96, 0.96, 0.96))
        if interpolate:
            ax.plot(x[:2], y[:2], color='black', linewidth=3,
                    label="Linear Interpolation")
            ax.plot(intp_x[intp_sample:], intp_y[intp_sample:], linewidth=3,
                    label="Cubic Hermite (bad slopes)")
        if show_good_slopes:
            ax.plot(x_pchip, y_pchip, linewidth=3,
                    label="Cubic Hermite (good slopes)")
        ax.plot(x, y, 'ko')
        for i in range(len(x)):
            ax.annotate(
                rf"$P_{i}$", xy=(x[i], y[i]),
                xytext=(0, 65 if i == 0 else -65),
                textcoords='offset points', ha='center',
                va='bottom' if i == 0 else 'top', fontsize=22,
                arrowprops=dict(arrowstyle='->', color='0.4', shrinkB=5),
            )
        if interpolate:
            ax.axhline(y=y[-1], color='0.5', linestyle='--', linewidth=0.75)
        ax.set(xlabel="Input", ylabel="Output",
               xlim=(-0.03, 1.03), ylim=(-0.03, 1.03),
               xticks=np.linspace(0.0, 1.0, 6),
               yticks=np.linspace(0.0, 1.0, 6))
        ax.xaxis.label.set_size(22)
        ax.yaxis.label.set_size(22)
        ax.tick_params(axis='both', labelsize=18)
        ax.grid(alpha=0.3)
        if interpolate:
            ax.legend(loc='lower right', fontsize=18)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, filename), dpi=150)
    plt.show()


def study_cubic_hermite_interpolation_functions():
    pass
    # study_cubic_hermite_polynominal_basic()
    # study_cubic_hermite_polynominal_advance()
    # study_cubic_hermite_polynominal()
    # plot_harmonic_mean()
    # plot_marmonic_mean_diff()
    # plot_cubi_hermite_spline_explanation()

    # study_quadratic_function()
    # plot_alpha_beta_plane()
    # plot_alpha_beta_plane_animation(output_path="./img/alpha_beta_3x3.mp4")
    # study_wighted_harmonic_mean()

    # my_plot_quadratic_hermite_spline()


def differentiate_cubic_hermite():
    """Differentiate the cubic Hermite polynomial with respect to t.

    Returns
    -------
    None

    Notes
    -----
    Treat h and the endpoint values and slopes as constants. Print the
    derivative as Python and LaTeX expressions. In LaTeX, place variable
    factors after parentheses and common integer factors before them.

    Examples
    --------
    >>> differentiate_cubic_hermite()  # doctest: +ELLIPSIS
    # Python
    dg_dt = ...
    """
    t, h = symbols('t h')
    f_i, f_ip1, d_i, d_ip1 = symbols('f_i f_{i+1} d_i d_{i+1}')
    g = (
        (2 * t**3 - 3 * t**2 + 1) * f_i
        + (t**3 - 2 * t**2 + t) * h * d_i
        + (-2 * t**3 + 3 * t**2) * f_ip1
        + (t**3 - t**2) * h * d_ip1
    )
    dg_dt = g.diff(t)
    python_names = dict(zip((f_ip1, d_ip1), symbols('f_ip1 d_ip1')))
    print('# Python')
    print(f'dg_dt = {dg_dt.xreplace(python_names)}')
    print('\nLaTeX:')
    latex_terms = []
    for variable_factor in (f_i, h * d_i, f_ip1, h * d_ip1):
        coefficient = dg_dt.coeff(variable_factor)
        integer_factor, polynomial = coefficient.as_content_primitive()
        prefix = latex(integer_factor) if integer_factor != 1 else ''
        latex_terms.append(
            rf'{prefix}\left({latex(polynomial)}\right)'
            rf' {latex(variable_factor)}'
        )
    print("g'(t) = " + ' + '.join(latex_terms))


def differentiate_cubic_hermite_part2():
    """Collect the derivative by powers of t and (x - x_i) and print LaTeX.

    Returns
    -------
    None

    Notes
    -----
    Substitute ``t = (x - x_i) / h``, treating nonzero h, Delta_i, and
    the endpoint slopes as constants. Keep powers of (x - x_i) unexpanded.
    Preserve the sign of the given
    term ``-6*t*(1 - t)*Delta_i``.

    Examples
    --------
    >>> differentiate_cubic_hermite_part2()  # doctest: +ELLIPSIS
    LaTeX (t):
    p'_i(x) = ...
    """
    t, x, x_i = symbols('t x x_i')
    h = symbols('h', nonzero=True)
    delta_i, d_i, d_ip1 = symbols('Delta_i d_i d_{i+1}')
    derivative = (
        6 * t * (1 - t) * delta_i
        + (3 * t**2 - 4 * t + 1) * d_i
        + (3 * t**2 - 2 * t) * d_ip1
    )
    derivative_t = collect(derivative.expand(), t)
    print('LaTeX (t):')
    print(
        "p'_i(x) = "
        + rf'\left({latex(derivative_t.coeff(t, 2))}\right)t^{{2}}'
        + rf' + \left({latex(derivative_t.coeff(t, 1))}\right)t'
        + rf' + {latex(derivative_t.coeff(t, 0))}'
    )

    derivative_x = derivative_t.subs(t, (x - x_i) / h)
    print('\nLaTeX (x - x_i):')
    print("p'_i(x) = " + latex(derivative_x))


def plot_eq39_condition():
    """Plot the equation 39 condition and save it to ``./img``.

    Returns
    -------
    None

    Examples
    --------
    >>> plot_eq39_condition()
    """
    sample_num_t = 101
    tolerance = 1e-12
    t_list = np.linspace(0, 1, sample_num_t)
    ab_min = 0
    ab_max = 6
    sample_num_ab = 1001
    alpha = np.linspace(ab_min, ab_max, sample_num_ab)
    beta = np.linspace(ab_min, ab_max, sample_num_ab)
    aa, bb = np.meshgrid(alpha, beta)
    ok_idx = np.ones_like(aa).astype(np.bool_)

    for t in t_list:
        qt = 3 * (aa + bb - 2) * (t ** 2) + 2 * (-2 * aa - bb + 3) * t + aa
        ok_idx_local = qt >= -tolerance
        ok_idx = np.logical_and(ok_idx, ok_idx_local)

    ok_alpha = aa[ok_idx]
    ok_beta = bb[ok_idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(ok_alpha, ok_beta, s=1)
    ax.axhline(y=3, color='k', linestyle="--", lw=1)
    ax.axvline(x=3, color='k', linestyle="--", lw=1)
    ax.set_xlabel(r'$\alpha$', fontsize=20)
    ax.set_ylabel(r'$\beta$', fontsize=20)
    ax.tick_params(axis='both', labelsize=16)
    fig.tight_layout()
    os.makedirs('./img', exist_ok=True)
    fig.savefig('./img/eq39_condition.png', dpi=100)
    plt.show()


def plot_pchip_alpha_comparison():
    """Plot how the initial slope affects a steep rise followed by a gentle rise.

    Returns
    -------
    None

    Notes
    -----
    The steepest secant starts at x=1. The alpha=2 curve rises faster
    from that knot than the alpha=1 curve. At the right knot, all five
    curves match the secant slope of the following interval.
    Save the overview and the slope comparison as separate PNG files.

    Examples
    --------
    >>> plot_pchip_alpha_comparison()
    """
    x = np.array([0, 1, 2, 3])
    y = np.array([0, 0.25, 4.5, 4.75])
    i = 1
    xi, xj = x[i:i+2]
    fi, fj = y[i:i+2]
    delta = (fj - fi) / (xj - xi)
    right_slope = (y[i+2] - fj) / (x[i+2] - xj)
    beta = right_slope / delta
    t = np.linspace(0, 1, 901)
    x_curve = xi + t * (xj - xi)

    overview_fig, overview = plt.subplots(
        figsize=(5.5, 5), constrained_layout=True)
    detail_fig, detail = plt.subplots(
        figsize=(5.5, 5), constrained_layout=True)
    for ax in (overview, detail):
        ax.set_facecolor('0.97')
        ax.set_xlabel(r'$x$', fontsize=14)
        ax.set_ylabel(r'$p(x)$', fontsize=14)
        ax.tick_params(labelsize=12)
        ax.grid(color='0.88', linewidth=0.7)
        ax.set_axisbelow(True)

    overview.axvspan(xi, xj, color='tab:blue', alpha=0.08)
    overview.plot(x, y, 'o--', color='0.35', markerfacecolor='black')
    overview.set(title=None, xticks=x)
    overview.set_xticklabels(['0', r'$x_i=1$', r'$x_{i+1}=2$', '3'])

    detail.axhline(fj, color='0.45', linestyle=':', linewidth=1.2)
    detail.plot(x[i-1:i+1], y[i-1:i+1], color='0.35', linestyle='--')
    detail.plot(x[i+1:i+3], y[i+1:i+3], color='0.35', linestyle='--')
    overshoot_offsets = {4: (12, 18), 5: (-12, 18)}
    for alpha, color, style in [(1, 'tab:blue', '--'),
                                (2, 'tab:green', '-'),
                                (3, 'tab:purple', (0, (5, 2, 1, 2, 1, 2))),
                                (4, 'tab:orange', ':'),
                                (5, 'tab:red', '-.')]:
        curve = quadratic_hermite_spline_core(
            t, xi, xj, fi, fj, alpha * delta, right_slope)
        detail.plot(x_curve, curve, color=color, linestyle=style,
                    linewidth=2.5, label=rf'$\alpha={alpha}$')
        if alpha in overshoot_offsets:
            peak = np.argmax(curve)
            offset = overshoot_offsets[alpha]
            detail.annotate(
                'Overshoot', xy=(x_curve[peak], curve[peak]),
                xytext=offset, textcoords='offset points',
                ha='left' if offset[0] > 0 else 'right', color=color, fontsize=12,
                arrowprops=dict(arrowstyle='->', color=color,
                                linewidth=1.3, mutation_scale=12))
    detail.plot([xi, xj], [fi, fj], 'ko', zorder=4)
    detail.set(title=None,
               xlim=(xi - 0.22, xj + 0.18), ylim=(0, 5.9),
               xticks=[xi, (xi + xj) / 2, xj])
    detail.set_xticklabels([r'$x_i=1$', '1.5', r'$x_{i+1}=2$'])
    detail.legend(loc='lower right', fontsize=13)

    output_dir = os.path.join(os.path.dirname(__file__), 'img')
    os.makedirs(output_dir, exist_ok=True)
    overview_fig.savefig(os.path.join(output_dir, 'pchip_sample_points.png'),
                         dpi=160)
    detail_fig.savefig(os.path.join(output_dir, 'pchip_alpha_comparison.png'),
                       dpi=160)
    plt.show()


def plot_hermite_monotonicity():
    """Compare monotone and overshooting cubics over the same interval.

    Returns
    -------
    None

    Notes
    -----
    Both cubics share the endpoints and the right slope. Only the left
    slope changes. Save the comparison to ``img/hermite_monotonicity.png``.

    Examples
    --------
    >>> plot_hermite_monotonicity()
    """
    xi, xj = 1, 2
    yi, yj = 0.25, 4.5
    secant = (yj - yi) / (xj - xi)
    t = np.linspace(0, 1, 901)
    x = xi + t * (xj - xi)
    fig, ax = plt.subplots(figsize=(6, 4.8), constrained_layout=True)
    ax.set_facecolor('0.97')
    ax.grid(color='0.88', linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set(xlim=(0.92, 2.08), ylim=(0, 5.8),
           xticks=[xi, xj], xticklabels=[r'$x_i$', r'$x_{i+1}$'])
    ax.set_xlabel(r'$x$', fontsize=14)
    ax.set_ylabel(r'$p(x)$', fontsize=14)
    ax.tick_params(labelsize=12)
    ax.axhline(yj, color='0.45', linestyle=':', linewidth=1.2)
    ax.plot([xi, xj], [yi, yj], 'ko', zorder=4)

    for alpha, color, style, label in (
            (2, 'tab:green', '-', 'Monotone'),
            (5, 'tab:red', '--', 'Non-monotone')):
        y = quadratic_hermite_spline_core(
            t, xi, xj, yi, yj, alpha * secant, 0.25)
        ax.plot(x, y, color=color, linestyle=style, linewidth=2.5, label=label)
        if alpha == 5:
            peak = np.argmax(y)
            ax.annotate(
                'Overshoot', xy=(x[peak], y[peak]), xytext=(-15, 16),
                textcoords='offset points', ha='right', color=color, fontsize=12,
                arrowprops=dict(arrowstyle='->', color=color, linewidth=1.3))
    ax.legend(loc='lower right', fontsize=11)

    output_dir = os.path.join(os.path.dirname(__file__), 'img')
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, 'hermite_monotonicity.png'), dpi=160)
    plt.close(fig)


def plot_pchip_harmonic_mean_comparison():
    """Compare PCHIP with a Hermite spline with scaled interior slopes.

    Returns
    -------
    None

    Notes
    -----
    Both interpolants share the knots and the endpoint slopes.
    Draw the tangents at each interior knot for comparison.
    Save the comparison to ``img/pchip_harmonic_mean_comparison.png``.

    Examples
    --------
    >>> plot_pchip_harmonic_mean_comparison()
    """
    slope_multiplier = 2 / 3
    x = np.array([0, 1, 6, 7, 8])
    y = np.array([0, 0.5, 6, 14, 15])
    pchip = PchipInterpolator(x, y)
    pchip_slopes = pchip.derivative()(x)
    scaled_slopes = pchip_slopes.copy()
    scaled_slopes[1:-1] *= slope_multiplier
    scaled_spline = CubicHermiteSpline(x, y, scaled_slopes)
    curve_x = np.linspace(x[0], x[-1], 701)
    tangent_offsets = np.array([-0.4, 0.4])

    fig, ax = plt.subplots(figsize=(5, 4.8), constrained_layout=True)
    ax.set_facecolor('0.97')
    ax.grid(color='0.88', linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel(r'$x$', fontsize=14)
    ax.tick_params(labelsize=12)
    ax.set(title=None, xticks=x)
    ax.set_ylabel(r'$p(x)$', fontsize=14)
    ax.plot(x, y, 'ko', zorder=4)

    scaled_label = rf'PCHIP interior slopes $\times {slope_multiplier:.3g}$'
    for interpolator, slopes, color, style, label, lw in (
            (pchip, pchip_slopes, 'tab:orange', '-', 'Appropriate Node Slope', 2.5),
            (scaled_spline, scaled_slopes, 'tab:blue', '--', 'Small Absolute Node Slope', 1.5)):
        ax.plot(curve_x, interpolator(curve_x), color=color,
                linestyle=style, linewidth=lw, label=label)
        # for xi, yi, slope in zip(x[1:-1], y[1:-1], slopes[1:-1], strict=True):
        #     ax.plot(xi + tangent_offsets, yi + slope * tangent_offsets,
        #             color=color, linestyle=':', linewidth=1.6)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color='0.4', linestyle=':', linewidth=1.6))
    # labels.append('Tangents at the interior knots')
    ax.legend(handles, labels, loc='upper left', fontsize=11)

    output_dir = os.path.join(os.path.dirname(__file__), 'img')
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, 'pchip_harmonic_mean_comparison.png'),
                dpi=160)
    plt.close(fig)


def plot_pchip_interpolation_comparison():
    """Plot linear, PCHIP, and cubic spline interpolants for two data sets.

    Returns
    -------
    None

    Notes
    -----
    The samples come from the MATLAB pchip documentation. The two plots
    cover a transition between flat regions and samples of the Bessel
    function of the first kind of order one.

    Examples
    --------
    >>> plot_pchip_interpolation_comparison()
    """
    flat_x = np.arange(-3, 4)
    flat_y = np.array([-1, -1, -1, 0, 1, 1, 1])
    bessel_x = np.arange(16)
    bessel_y = j1(bessel_x)
    output_dir = os.path.join(os.path.dirname(__file__), 'img')
    os.makedirs(output_dir, exist_ok=True)

    for x, y, title, filename, legend_location in (
            (flat_x, flat_y, 'Transition between flat regions',
             'pchip_interpolation_comparison_flat.png', 'lower right'),
            (bessel_x, bessel_y, r'Interpolation of Bessel samples $J_1(x)$',
             'pchip_interpolation_comparison_bessel.png', 'upper right')):
        xq = np.linspace(x[0], x[-1], 100 * (x[-1] - x[0]) + 1)
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        ax.set_facecolor('0.97')
        ax.grid(color='0.88', linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set(title=None, xlabel=r'$x$', ylabel=r'$y$')

        ax.plot(x, y, 'ko', markersize=4.5, zorder=4, label='Sample points')
        ax.plot(xq, PchipInterpolator(x, y)(xq), color='tab:orange',
                linewidth=2.8, label='PCHIP')
        ax.plot(xq, np.interp(xq, x, y), color='tab:blue', linestyle='--',
                linewidth=1.4, label='Linear interpolation')
        ax.plot(xq, CubicSpline(x, y, bc_type='not-a-knot')(xq),
                color='tab:green', linestyle='-.', linewidth=1.8, label='Spline Interpolation')
        ax.legend(loc=legend_location)
        fig.savefig(os.path.join(output_dir, filename), dpi=160)
        plt.close(fig)


def study_pchip_functions():
    pass
    # plot_sample_cubic_hermite_tone_mapping()
    # differentiate_cubic_hermite()
    # differentiate_cubic_hermite_part2()
    # plot_eq39_condition()
    # plot_pchip_alpha_comparison()
    # plot_hermite_monotonicity()
    # plot_pchip_harmonic_mean_comparison()
    plot_pchip_interpolation_comparison()


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    # study_cubic_hermite_interpolation_functions()
    study_pchip_functions()
