import marimo

__generated_with = "0.17.6"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    diffusion of a dissolved drug out of a spherical gel into fluid in the human body.

    $$c(r,t) = 2c_0 \sum_{n=1}^{\infty} (-1)^{n+1} \operatorname{sinc}\!\left(\frac{nr}{R}\right) \exp\!\left(-\frac{n^2\pi^2 D t}{R^2}\right)$$
    """)
    return


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 14})
    return mo, mpl, np, plt


@app.cell
def _():
    # ---- Parameters (from Rorrer's book) -----------------------------------
    R = 0.326        # sphere radius [cm]
    D = 3e-7         # diffusion coefficient [cm^2/s]
    c0 = 100.0       # initial concentration [mg/cm^3]
    times_hr = [1, 3, 12, 24, 36]   # times to plot [hr]
    N_TERMS = 2000   # series terms; more are needed at very early times
    # ------------------------------------------------------------------------
    return D, N_TERMS, R, c0, times_hr


@app.cell
def _(D, N_TERMS, R, c0, np):
    def concentration(r, t):
        n = np.arange(1, N_TERMS + 1)[:, None]          # column of mode numbers
        rho = np.asarray(r)[None, :] / R                # dimensionless radius
        signs = (-1.0) ** (n + 1)
        decay = np.exp(-(n * np.pi) ** 2 * D * t / R**2)
        return 2 * c0 * np.sum(signs * np.sinc(n * rho) * decay, axis=0)

    def fraction_released(t):
        n = np.arange(1, N_TERMS + 1)[:, None]
        t = np.atleast_1d(t)[None, :]
        terms = np.exp(-(n * np.pi) ** 2 * D * t / R**2) / n**2
        return 1 - (6 / np.pi**2) * np.sum(terms, axis=0)
    return concentration, fraction_released


@app.cell
def _(D, R, np):
    r = np.linspace(0, R, 400)
    timescale = R**2 / D  # characteristic diffusion time [s]
    return r, timescale


@app.cell
def _(R, c0, concentration, mpl, np, plt, r, times_hr):
    _fig, _ax = plt.subplots(figsize=(7, 4.8))

    # Map time values (not list positions) onto the colormap.
    # Truncate viridis at 0.9 so the latest curve isn't pale yellow.
    _cmap = mpl.colors.ListedColormap(plt.cm.viridis(np.linspace(0, 1, 256)))
    _norm = mpl.colors.Normalize(vmin=0, vmax=max(times_hr))

    _ax.axhline(c0, color=_cmap(_norm(0)), ls="--", lw=1, label="t = 0")
    for _t_hr in times_hr:
        _t = _t_hr * 3600
        _ax.plot(r, concentration(r, _t), color=_cmap(_norm(_t_hr)),
                 label=f"t = {_t_hr:g} hr", lw=3)

    _fig.colorbar(
        mpl.cm.ScalarMappable(norm=_norm, cmap=_cmap), ax=_ax, label="t [hr]"
    )

    _ax.set_xlabel("$r$ [cm]")
    _ax.set_ylabel("$c(r, t)$ [mg/cm³]")
    _ax.set_title("Concentration profile inside the sphere")
    _ax.set_xlim(0, R)
    _ax.set_ylim(0, 1.05 * c0)
    _ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("c_of_r_t.pdf", format="pdf")
    _fig
    return


@app.cell
def _(
    D,
    R,
    c0,
    concentration,
    fraction_released,
    np,
    plt,
    times_hr,
    timescale,
):
    # Plot 2: center concentration and fraction released vs time
    _t_grid = np.linspace(1, max(times_hr) * 3600, 500)
    _center = [concentration([0.0], _t)[0] / c0 for _t in _t_grid]

    _fig, _ax = plt.subplots(figsize=(7, 4.8))
    _ax.plot(_t_grid / 3600, _center, label="center concentration\n$c(0, t)/c_0$", lw=3)
    _ax.plot(_t_grid / 3600, fraction_released(_t_grid),
             label="fraction released", lw=3)

    _ax.set_xlabel("t [hr]")
    _ax.set_ylabel("dimensionless")
    _ax.set_title(f"depletion of the sphere over time\n"
                  f"R = {R * 10:g} mm,  D = {D:g} cm²/s,  R²/D = {timescale / 3600:.1f} hr")
    _ax.set_ylim(0, 1.05)
    _ax.legend()
    _ax.grid(alpha=0.3)
    _fig.tight_layout()
    plt.savefig("center_conc_and_fraction_released.pdf", format="pdf")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## cross-section of the sphere

    by symmetry $c$ depends only on $r$, so a slice through the center shows the full field.
    """)
    return


@app.cell
def _(R, c0, concentration, np):
    # Square grid over the cross-section; points outside the sphere are NaN (transparent)
    _N_PIX = 301
    _x = np.linspace(-R, R, _N_PIX)
    _X, _Y = np.meshgrid(_x, _x)
    _rho = np.sqrt(_X**2 + _Y**2)
    _outside = _rho > R
    _r_line = np.linspace(0, R, 400)

    def disk_image(t):
        """2D array of c(r,t) over the circular cross-section at time t [s]."""
        if t <= 0:
            _c_line = np.full_like(_r_line, c0)   # initial condition (avoids Gibbs at t = 0)
        else:
            _c_line = concentration(_r_line, t)
        _img = np.interp(_rho, _r_line, _c_line)
        _img[_outside] = np.nan
        return _img
    return (disk_image,)


@app.cell
def _(mo, times_hr):
    time_slider = mo.ui.slider(
        start=0, stop=max(times_hr), step=0.25, value=0,
        label="t [hr]", show_value=True, full_width=True,
    )
    time_slider
    return (time_slider,)


@app.cell
def _(R, c0, disk_image, fraction_released, plt, time_slider):
    _t = time_slider.value * 3600
    _fig, _ax = plt.subplots(figsize=(6.5, 5.5))
    _im = _ax.imshow(disk_image(_t), extent=[-R, R, -R, R], origin="lower",
                     cmap="viridis", vmin=0, vmax=c0)
    _ax.add_patch(plt.Circle((0, 0), R, fill=False, color="black", lw=2))
    _fig.colorbar(_im, ax=_ax, label="$c$ [mg/cm³]")

    _released = 0.0 if _t <= 0 else fraction_released(_t)[0]
    _ax.set_title(f"t = {time_slider.value:g} hr,  released = {100 * _released:.0f}%")
    _ax.set_xlabel("$x$ [cm]")
    _ax.set_ylabel("$y$ [cm]")
    _ax.set_aspect("equal")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
