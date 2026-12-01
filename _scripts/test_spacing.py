import numpy as np
import espressomd
from functions import *

# system = espressomd.System(box_l=[90] * 3)
# system.time_step = 0.1
# system.cell_system.skin = 3  # Skin parameter for the Verlet lists
# system.periodicity = [True, True, True]

# n_particles = 512

# axes = np.array(
#     [1, 1, 10]
# )

# # find upper and lower bound volumes of ellipsoid
# MAX_VOLUME_FRACTION = 0.74048  # Hcp packing 3D
# ell_vol = ellipsoid_volume(axes)

# # lower bound is volume of hcp fraction per particle
# ell_vol_lower_bound = n_particles * np.pi/6 / MAX_VOLUME_FRACTION
# # upper bound is volume of 1 per particle
# ell_vol_upper_bound = n_particles
# # convert to scaling factors to be aplied to ellipsoid axes
# scaling_factor = (ell_vol_lower_bound / ell_vol)**(1/3)
# upper_bound_factor = (ell_vol_upper_bound / ell_vol)**(1/3)

# effective_factor = axes[0]*scaling_factor-0.5
# upper_bound_factor /= effective_factor

# # variable for Ellipsoid dimensions
# axes = np.array([scaling_factor * i for i in axes])
# # would now theoretically encompass all spheres, but we want the ell surface through the centers of outermost particles
# axes = axes - 0.5
# # copy of original so we can calculate new value of axes later
# OG_AXES = list(axes)


# print("Particle_NR: ", n_particles)
# # Generate list of positions
# spacing = 1
# while True:
#     arr_of_points = hex_ellipsoid_points(
#         axes[0], axes[1], axes[2], spacing=spacing)
#     if (len(arr_of_points) > n_particles):
#         break
#     spacing -= 0.01
# print("INITIAL SPACING:", spacing)

# # Place particles
# for i, pos in enumerate(arr_of_points):
#     if i == n_particles:
#         break
#     system.part.add(pos=pos)

# p = system.part.add(pos=[0, 0, axes[2]])
# p.director = [0, 0, 0]
# writevtk(f"_data/vtk_frames/one_go/frame.vtk",
#          system, half_box_shift=True, dir=True)


axes = np.array([10.0, 8.0, 5.0])

test_positions = np.array([
    [20.0, 0.0, 0.0],
    [0.0, 20.0, 0.0],
    [0.0, 0.0, 20.0],
    [20.0, 20.0, 20.0],
])

projected = shift_particle(test_positions, axes, True)

for p in projected:
    value = (
        (p[0] / axes[0])**2 +
        (p[1] / axes[1])**2 +
        (p[2] / axes[2])**2
    )
    print(f"Position: {p}, Ellipsoid value: {value}")
