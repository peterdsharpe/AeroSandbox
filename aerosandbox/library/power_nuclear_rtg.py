import aerosandbox.numpy as np
from aerosandbox._renamed import module_getattr

### A few functions to take a WAG at the *technological* feasibility of
#   a nuclear-RTG-powered airplane. Not at all endorsing this as a good idea,
#   just a fascinating one that's surprisingly technologically feasible with Polonium-210.

# Aircraft uses:
# There's speculation that the Russians might already be flying this?
# Source (Overview): https://theconversation.com/nuclear-powered-missile-accident-in-russia-what-really-happened-121966
# Source (Russian press release): http://rosatom.ru/journalist/news/zayavlenie-departamenta-kommunikatsiy-goskorporatsii-rosatom/
# Source (American perspective): https://foreignpolicy.com/2019/08/12/russia-mysterious-explosion-arctic-putin-chernobyl/

# How it's made:
# Po-210 is created by neutron bombardment of (stable) bismuth-209 in a nuclear reactor.
# This forms radioactive bismuth-210 (half-life: 5 days), which decays to Po-210 via beta decay.
# Source: https://personal.ems.psu.edu/~radovic/Polonium_specs.pdf

# Cost:
# Po-210 appears to be affordable, at least in milligram amounts (used in manufacturing
# processes for things as simple as static elimination).
# Source: https://personal.ems.psu.edu/~radovic/Polonium_specs.pdf

# Safety:
# Alpha emitter, so safe as long as it's not ingested or inhaled. If ingested, it has a LD50 of 0.7 micrograms.
# If inhaled, it's about 20% of that.
# Source: https://personal.ems.psu.edu/~radovic/Polonium_specs.pdf

# Supply:
# Only 100 grams of Po-210 is produced each year, almost all in Russia.
# Source: https://www.nrc.gov/reading-rm/doc-collections/fact-sheets/polonium.html
# This seems to be an insurmountable issue.

_helium_4_mass_amu = 4.002603254  # mass of a Helium-4 atom
_po_210_mass_amu = 209.9828736  # mass of a Polonium-210 atom
_pb_206_mass_amu = 205.9744653  # mass of a Lead-206 atom
_po_210_half_life = 138.376 * 86400  # s
_c = 299792458  # m/s, speed of light


def po210_specific_power(days_after_formation=0):
    """
    Compute the thermal power of a mass of pure Polonium-210, per kilogram of the initial mass.

    Fresh Polonium-210 gives about 140 kW/kg, and half of this after 138 days.

    Source: https://en.wikipedia.org/wiki/Polonium-210

    Parameters
    ----------
    days_after_formation
        Time elapsed since the Po-210 was formed [days].

    Returns
    -------
    Vectorizable
        The specific power [W/kg].
    """
    # The decay to Lead-206 and an alpha particle releases the difference in mass as energy (5.41 MeV per atom).
    specific_energy = (
        (_po_210_mass_amu - _helium_4_mass_amu - _pb_206_mass_amu) / _po_210_mass_amu * _c**2
    )  # J/kg
    decay_rate = np.log(2) / _po_210_half_life  # 1/s
    return (
        specific_energy
        * decay_rate
        * np.exp(-decay_rate * days_after_formation * 86400)
    )


__getattr__ = module_getattr(
    globals(),
    {
        name: f"{__name__}._{name}"
        for name in "helium_4_mass_amu po_210_mass_amu pb_206_mass_amu po_210_half_life c".split()
    },
)
