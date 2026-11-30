# kobe_takatori_1995.txt

The ground acceleration recorded at JR Takatori station in the 1995 Hyogo-ken Nanbu (Kobe) earthquake, three
components, as input to the 2007 E-Defense shake-table test of a four-story steel building.

- 4096 samples at 0.01 s, from 0.01 s to 40.96 s.
- Columns, in order: time (s), NS, EW, UD acceleration (m/s^2). The first line is a `#` header.
- The `shake_table_collapse.py` example maps EW to x, NS to y and UD to z.

Copied unchanged from sheet `TimeHistory` of `Acc_Spectra0731.xls`, in "Test Documents/Acc and Spectrum" of
"Collapse of Four-Story Steel Building at E-Defense", a community dataset of the SimCenter on DesignSafe-CI
(Simulation and Experimental Datasets).

# lumbar_spine.npz

The 49-year-old female L1-L5 lumbar spine of `biomechanics/lumbar_spine.py`, built by
`docs/tools/lumbar_spine/make_lumbar_spine.py` from `49F_L15_tet10.feb`.

- Source: Finley SM, Brodke DS, Spina NT, DeDen CA, Ellis BJ (2018), "FEBio finite element models of the human lumbar
  spine", Computer Methods in Biomechanics and Biomedical Engineering 21(6), doi:10.1080/10255842.2018.1478967; model:
  project 57 of the FEBio model repository, https://repo.febio.org/permalink/project/57.
- The mesh is used as published, without repair: 61,456 ten-node tetrahedra on 99,769 nodes. Only the 14,953 corner
  nodes (float32, m) and the corner connectivity (int32) are stored; the midside nodes lie on the straight edges, so
  a quadratic body built from them has the published geometry.
- Per tetrahedron, one of 10 parts (`part_names`) with its Young's modulus (Pa) and Poisson's ratio, from the paper's
  Table 1. Two stand-ins: the cortical bone and the two rigid endplates are isotropic (E = 9333 MPa, nu = 0.35, the
  mean of the orthotropic moduli), and the annulus matrix is neo-Hookean (E = 1 MPa, nu = 0.4) in place of
  Holmes-Mow. The nuclei's 0.1 MPa preload is not included.
- `annulus_fibers`: two fiber directions per annulus tetrahedron, at 45 degrees either way from the disc's
  circumference, evaluated from the file's cylindrical fiber definition as FEBio's `FECylindricalVectorGenerator` does.
- Ligaments: the 292 spring elements of the file's 28 sets, as their end points (`ligament_ends`, m), their set
  (`ligament_set`, an index into `ligament_set_names`), and the set's force law a (exp(b dL) - 1) as `ligament_force`
  a (N) and `ligament_rate` b (1/m). Twenty sets reproduce the file's curve to 0.06%; the eight ISL and SSL sets are
  least-squares fits below 5 N. The file gives the L2-L5 facet capsules the interspinous curve; the L1-L2 capsule
  curve is used for them instead.
