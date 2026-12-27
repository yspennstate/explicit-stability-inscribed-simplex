# Explicit stability for the faces of a simplex inscribed in a sphere

[Paper (PDF)](paper/main.pdf)

Zenodo: [doi:10.5281/zenodo.24708115](https://doi.org/10.5281/zenodo.24708115) (all versions).

Yitzchak Shmalo, Einstein Institute of Mathematics, The Hebrew University of Jerusalem.

Among all simplices inscribed in a sphere, the regular simplex has the largest surface area, and more generally, for
0 < λ ≤ 2, the largest sum of λ-th powers of the volumes of its k-dimensional faces. The paper proves a quadratic
stability version of this fact with an explicit constant. If S is an n-simplex with circumradius R, 2 ≤ k ≤ n and
0 < λ ≤ 2, then the sum of the λ-th powers of the k-face volumes of S is at most R^(kλ) times the same sum for the
regular simplex of circumradius one, multiplied by 1 - δ²/((4 + n(n-1)) max{1, 4/(kλ)}), where δ is the largest
distance from a vertex of the rescaled simplex to the matching vertex of the nearest regular simplex. The exponent two
cannot be lowered. For surface area in dimension n ≥ 3 this is the explicit stability estimate that Hug and Schneider
noted was not available in their work on large typical cells of Poisson-Delaunay tessellations, and for volume it
gives an explicit constant.

- `paper/main.tex`, `paper/main.pdf`: the paper (amsart, compiled with Tectonic).
- `paper/check_surface_stability.py`: the numerical check of Section 6 (Python 3 with NumPy);
  `python check_surface_stability.py` prints `paper/check_surface_stability.txt`.
- `SHA256SUMS`: checksums of the files above.
