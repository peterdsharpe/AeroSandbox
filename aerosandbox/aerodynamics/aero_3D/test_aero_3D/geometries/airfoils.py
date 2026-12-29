"""Airfoils for tests: NeuralFoil's aerodynamics through an airfoil's own method, with or without its moment."""

import aerosandbox as asb


class AirfoilWithMoment(asb.Airfoil):
    """NeuralFoil's aerodynamics, through an airfoil's own method, as in `AirfoilWithoutMoment`."""

    def get_aero_from_neuralfoil(self, *args, **kwargs):
        return super().get_aero_from_neuralfoil(*args, **kwargs)


class AirfoilWithoutMoment(asb.Airfoil):
    """NeuralFoil's lift and drag, without its pitching moment."""

    def get_aero_from_neuralfoil(self, *args, **kwargs):
        aero = super().get_aero_from_neuralfoil(*args, **kwargs)
        return {**aero, "CM": aero["CM"] * 0}
