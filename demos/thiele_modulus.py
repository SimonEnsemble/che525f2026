import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        'font.size': 14,          # Base font size for text elements
        'lines.linewidth': 2.5,   # Default line thickness
    })
    return np, plt


@app.cell
def _(np):
    def cA_of_z(z, phi):
        return np.sinh(phi * z) / z / np.sinh(phi)

    return (cA_of_z,)


@app.cell
def _(np):
    def eta(phi):
        return 3 / phi * (1 / np.tanh(phi) - 1 / phi)

    return (eta,)


@app.cell
def _(cA_of_z, np, plt):
    zs = np.linspace(0, 1, 100)
    phi_series = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]

    cmap = plt.cm.viridis
    norm = plt.Normalize(min(phi_series), max(phi_series))

    plt.figure()
    plt.xlabel("$z=r/R$")
    plt.ylabel("$c_A(z)/c_A^\infty$")
    for phi in phi_series:
        plt.plot(zs, cA_of_z(zs, phi), color=cmap(norm(phi)))
    plt.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=plt.gca(), 
        label=r"Thiele modulus, $\phi=R\sqrt{k_1/D}$"
    )
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.savefig("thiele.pdf", format="pdf")
    plt.show()
    return


@app.cell
def _(eta, np, plt):
    phis = np.logspace(-2, 2, 200)  # 10^-2 to 10^2

    plt.figure()
    plt.xlabel(r"Thiele modulus, $\phi=R\sqrt{k_1/D}$")
    plt.ylabel(r"effectiveness factor, $\eta$")
    plt.gca().set_xscale('log')
    plt.plot(phis, eta(phis), clip_on=False)
    plt.xlim([0.01, np.max(phis)])
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.savefig("thiele_efficiency.pdf", format="pdf")
    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
