# Example data

Measured ALD depth profiles from PillarHall lateral high-aspect-ratio (LHAR) structures, taken from the literature. They are the experimental datasets used in the paper (Sec. II C and III B).

## File format

Every file is a CSV with a header and two columns:

| Column | Symbol | Meaning |
|---|---|---|
| `Distance` | ξ | Depth into the channel, dimensionless: ξ = z / (1000 · H), with z the distance from the opening and H the channel height. ξ = 0 is the opening and ξ = 1 the end of the modelled channel (aspect ratio 1000). For a PillarHall chip with H = 500 nm, ξ = 1 is 500 µm. |
| `Normalized signal` | θ | Film thickness (or measured signal) divided by its saturated value near the opening, so θ ≈ 1 where the film is fully grown and θ ≈ 0 where there is no growth. |

`BAPAO.load_experimental_profile_csv` reads this format; other columns are ignored.

## Sources

| Files | Process | Source |
|---|---|---|
| `TMA_Puurunen_1.csv`, `TMA_Puurunen_2.csv`, `TMA_Puurunen_3.csv` | Al₂O₃, TMA + H₂O, 300 °C, 500 cycles (TMA-limited) | Puurunen & Ylivaara [1], published in Yim et al. [2] |
| `TMA_Arts.csv` | Al₂O₃, TMA + H₂O (TMA-limited) | Arts et al. [3] |
| `H2O_arts_cut.csv`, `H2O_arts_early_stop.csv` | Al₂O₃, TMA + H₂O (H₂O-limited) | Arts et al. [3] |
| `SiO2_arts_{3.8s,12s,38s,120s}.csv` | SiO₂ PEALD, BDEAS + O₂/Ar plasma, plasma exposure times 3.8, 12, 38 and 120 s | Arts et al. [4, 5] |
| `SiO2_arts_*_compensated.csv` | as above | The same profiles, compensated for the linear initial slope as described in the paper (Fig. 5) |

<!-- TODO(Freek): state per file whether the values come from the authors' raw data or were digitised from a published figure, and what the _1/_2/_3 Puurunen files are (three line scans? three chips?). For H2O_arts_cut vs H2O_arts_early_stop, say where each was cut. -->

### Changes made to the source data

All profiles were converted to the format above: the depth was converted to ξ, and the thickness was normalised to its saturated value. The `_compensated` files have also had the initial slope subtracted. The `_cut` and `_early_stop` files were truncated in depth.

### Licences

The Puurunen & Ylivaara data [1] is published on Zenodo under the [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) licence and is redistributed here, in converted form, under the same terms. The other profiles are reproduced from the cited publications for validation purposes; please cite the original work when you use them.

## References

[1] R. L. Puurunen and O. M. E. Ylivaara, "ALD Al2O3 thickness profile in microscopic rectangular channel, TMA-water 300 degC 500 cycles, PillarHall(TM) LHAR3-1b, V0001", Zenodo (2021). doi:[10.5281/zenodo.3974438](https://doi.org/10.5281/zenodo.3974438)

[2] J. Yim, O. M. E. Ylivaara, M. Ylilammi, V. Korpelainen, E. Haimi, E. Verkama, M. Utriainen and R. L. Puurunen, "Saturation profile based conformality analysis for atomic layer deposition: aluminum oxide in lateral high-aspect-ratio channels", *Phys. Chem. Chem. Phys.* (2020). doi:[10.1039/D0CP03358H](https://doi.org/10.1039/D0CP03358H)

[3] K. Arts, V. Vandalon, R. L. Puurunen, M. Utriainen, F. Gao, W. M. M. Kessels and H. C. M. Knoops, "Sticking probabilities of H2O and Al(CH3)3 during atomic layer deposition of Al2O3 extracted from their impact on film conformality", *J. Vac. Sci. Technol. A* **37**, 030908 (2019). doi:[10.1116/1.5093620](https://doi.org/10.1116/1.5093620)

[4] K. Arts, M. Utriainen, R. L. Puurunen, W. M. M. Kessels and H. C. M. Knoops, "Film Conformality and Extracted Recombination Probabilities of O Atoms during Plasma-Assisted Atomic Layer Deposition of SiO2, TiO2, Al2O3, and HfO2", *J. Phys. Chem. C* **123**, 27030–27035 (2019). doi:[10.1021/acs.jpcc.9b08176](https://doi.org/10.1021/acs.jpcc.9b08176)

[5] K. Arts, S. Deijkers, R. L. Puurunen, W. M. M. Kessels and H. C. M. Knoops, "Oxygen Recombination Probability Data for Plasma-Assisted Atomic Layer Deposition of SiO2 and TiO2", *J. Phys. Chem. C* **125**, 8244–8252 (2021). doi:[10.1021/acs.jpcc.1c01505](https://doi.org/10.1021/acs.jpcc.1c01505)
