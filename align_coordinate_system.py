import glob
import hashlib
import inspect
import math
import os
from multiprocessing import Process, Queue, Semaphore
import shutil
import easygui
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io

from coordsysalign.multiprocessing_fns import (
    SharedMemory,
    process_out_files_mult_point_tor,
    put_to_queue,
    read_file,
    read_file_loop,
    read_file_mean_aoi_pos_2d,
    read_file_point_loop,
    read_file_pos_2d_at_index,
    calculate_indiv_yaw_rotmat,
)
from coordsysalign.transformation_fns import (
    calculate_circle_rotation_matrix,
    find_x_rotation_matrix,
    correct_pitch_in_out_file,
    find_all_yaw_bands,
    fit_circle_and_rotmat,
)
from geomfitty import fit3d, geom3d

TOR_RUN_NAME = "S1"

# Weights for the torsion pair selection
TOR_DZ_MAX = None  # mm, hard limit for the radial offset |dz|; None = off
TOR_DZ_REF = 10.0  # mm, |dz| at which the geometry term doubles
TOR_EXP_DZ = 2.0  # penalty exponent for |dz|
TOR_EXP_DY = 4.0  # exponent for the chord distance |dy| (old cost function: 1)
TOR_EXP_SIGMA = 4.0  # exponent for the uncertainty term (old cost function: 8)

# Use every n-th point that is visible in frame 0 as candidate (1 = all points).
SUBSET_STEP = 2

# ----------------------------------------------------------------------------------------------------------------------
# Define input values.
# ----------------------------------------------------------------------------------------------------------------------

# Set the values of the boolean flags used to control the program flow.
SAVE_OUTPUT_FLAG = False  # Save the transformed .out files / Don't save them
SUBSET_FLAG = False  # Specify a subset of the complete raw .out file data set / Use the complete dataset

HYBRID_YAW_CORR_FLAG = True  # Transform each .out file with a rotation matrix calculated from its coordinates / Use an average rotation matrix for the whole data set

BLADE_PITCH_CORR_FLAG = False  # Use a pitch angle time-series to eliminate the pitch angle of ech blade

# Specify the number of processors used to read and write on the files.
N_PROCESSES = 12

# Specify the number of marked blades. This number is used to identify the AoIs closest to the rotor hub.
N_MARKED_BLADES = 3

# Specify the number of point pairs used for the torsion calculation
N_TOR_POINT_PAIRS = 25

# List the variables that should be stored in the final .csv files. The first column of the file will always contain
# the index.
variables_export_name_out_file = [
    "X",
    "Y",
    "Z",
    "U",
    "V",
    "W",
    "SIGMA_X",
    "SIGMA_Y",
    "SIGMA_Z",
    "sigma",
]

# List the column titles to be used in the .csv files.
variables_export_name_csv_file = [
    '"Index [1]"',
    '"X [mm]"',
    '"Y [mm]"',
    '"Z [mm]"',
    '"U [mm]"',
    '"V [mm]"',
    '"W [mm]"',
    '"Sigma_X [mm]"',
    '"Sigma_Y [mm]"',
    '"Sigma_Z [mm]"',
    '"sigma [pixel]"',
]

if __name__ == "__main__":
    out_file_dir = easygui.diropenbox("Select the folder containing the .out files")
    print("Directory containing the .out files: ", out_file_dir)
    out_file_list = sorted(glob.glob(out_file_dir + "/*.out"))

    if SUBSET_FLAG:
        subset_size = int(input(f"Specify how many files should be considered (must be <= {len(out_file_list)}): "))
        if subset_size <= len(out_file_list):
            out_file_list = out_file_list[:subset_size]
        else:
            print("Invalid subset size!")
            exit()
    else:
        pass

    n_frames = len(out_file_list)

    # ------------------------------------------------------------------------------------------------------------------
    # Find suitable measurement points using the information from the first frame.
    # -------------------------------------------------------------------------------------------------------------------

    print("\r", "Step 1/5: Search for suitable measurement points...", end="")

    # Read the first .out file from the folder. The returned arrays contain information of all the points in that first
    # frame.
    found_array_f0, coordinates_f0, xyz_sigmas_f0, aoi_number_f0, index_in_aoi_f0 = (
        read_file(out_file_list[0], None)
    )

    # Extract the indexes of the points that are visible in the first frame.
    found_indices_f0 = np.nonzero(found_array_f0 == 1)[0]

    # Use every SUBSET_STEP-th visible point as candidate.
    test_subsets_list = found_indices_f0[::SUBSET_STEP]

    # Initialize the class instances from the multiprocessing package needed for the parallel processing of the .out files. The
    # previously found test_subsets_list is specified so not all the points in the file need to be read.
    shared_mem = SharedMemory(
        [
            found_array_f0[test_subsets_list],
            coordinates_f0[test_subsets_list],
            xyz_sigmas_f0[test_subsets_list],
            aoi_number_f0[test_subsets_list],
        ]
    )

    file_path_queue = Queue(maxsize=30)

    put_to_queue_process = Process(
        target=put_to_queue, args=(out_file_list, file_path_queue, N_PROCESSES)
    )
    put_to_queue_process.start()

    workers = []
    for _ in range(N_PROCESSES):
        worker = Process(
            target=read_file_loop, args=(file_path_queue, shared_mem, test_subsets_list)
        )
        worker.start()
        workers.append(worker)

    # Pre-allocate arrays to store the cumulative sum information of each of the subset points throughout all the
    # available frames.
    visible_counter = np.ones(len(test_subsets_list), int)
    sigmas = np.zeros(len(test_subsets_list), float)
    distance = np.ones(len(test_subsets_list), float)

    # Define the initial value of the tracker variables for the first iteration.
    last_coordinates = None
    found_last_time = None

    # Extract the data contained in each .out file and update the cumulative sums for visibility,
    # uncertainty (sigmas), and distance.
    file_counter = 0
    for out_file in out_file_list:
        found_array, coordinates_pt_trckd, xyz_sigmas, aoi_number = shared_mem.get()

        # Count how many times each point was visible throughout the measurement.
        visible_counter = visible_counter + found_array

        # Determine the indices of the points that are visible for the current frame
        found_indices = np.nonzero(found_array == 1)[0]

        # Add the uncertainty values for the visible points for each frame.
        sigmas[found_indices] = sigmas[found_indices] + np.linalg.norm(
            xyz_sigmas[found_indices], axis=1
        )

        # Capture the edge case for the first file.
        if last_coordinates is None:
            last_coordinates = coordinates_pt_trckd
            found_last_time = found_array
            continue

        else:
            # Find the indexes of the points that are visible in both the current and the previous file.
            indices_found_2f = np.nonzero((found_array + found_last_time) == 2)[0]

            # Compute the distance traveled between the last and the current frame
            distance[indices_found_2f] = (
                distance + np.linalg.norm(last_coordinates - coordinates_pt_trckd, axis=1)
            )[indices_found_2f]

            # Prepare the last_coordinates and found_last_time arrays for the next loop of calculations
            last_coordinates = coordinates_pt_trckd.copy()
            found_last_time = found_array

        file_counter = file_counter + 1

        print(
            "\r",
            "Step 1/5: Search for suitable measurement points... ",
            int((file_counter / len(out_file_list)) * 100),
            "%",
            end="",
        )

    # Wait until all the individual reading processes are finished
    put_to_queue_process.join()
    for worker in workers:
        worker.join()

    print("\r", "Step 1/5: Search for suitable measurement points...  100 %")

    # Mittlere Unsicherheit je Kandidat über alle Frames, in denen er sichtbar war.
    # visible_counter startet bei 1 (np.ones), daher -1 für die tatsächliche Anzahl.
    n_visible = np.maximum(visible_counter - 1, 1)
    sigma_mean = sigmas / n_visible

    # ------------------------------------------------------------------------------------------------------------------
    # Compute the needed AoI arrays (AoI number, order, Blade, etc)
    # ------------------------------------------------------------------------------------------------------------------

    # Find the index of the point for which the product of the average distance per frame and the uncertainty per frame is
    # the smallest (i.e. the point with the least movement). An additional soft constraint is added so the point to be
    # visible at least 90% of the time.
    index_least_movement = np.argmin(
        (distance / visible_counter) * (sigmas / visible_counter)
        + np.where(
            visible_counter >= np.max(visible_counter) * 0.9, 1, np.max(distance) * 1000
        )
    )

    # Find the index of the point for which the product of the inverse of the distance per frame and the uncertainty
    # per frame is the smallest (i.e. the point with the most movement). An additional soft constraint is added so the
    # point to be visible at least 90% of the time.
    index_most_movement = np.argmin(
        (1000 / (distance / visible_counter)) * (sigmas / visible_counter)
        + np.where(
            visible_counter >= np.max(visible_counter) * 0.9, 1, np.max(distance) * 1000
        )
    )

    # Determine the number of unique AoIs in the WEA
    available_aoi_ids = np.unique(aoi_number_f0)

    # Find a single point for each AoI that can be later used to measure the deformation of the
    # blade. Similarly to the previous case, this point should be visible most of the time and its uncertainty should
    # be low.
    interesting_subsets = []
    id_counter = 0
    for local_aoi_id in available_aoi_ids:
        # Find the indexes of the points that are located within the current AoI.
        local_sub_ids = np.nonzero(aoi_number_f0[test_subsets_list] == local_aoi_id)[0]

        # Find index of the point within the current AoI which has the smallest uncertainty and is visible at least
        # 90% of the time.
        id_of_good_subset = id_counter + np.argmin(
            (sigmas[local_sub_ids] / visible_counter[local_sub_ids])
            + np.where(
                visible_counter[local_sub_ids]
                >= np.max(visible_counter[local_sub_ids]) * 0.9,
                1,
                np.max(distance[local_sub_ids]) * 1000,
            )
        )

        # Append the found index to the interesting_subsets list.
        interesting_subsets.append(id_of_good_subset)

        # Take into consideration the offset for the computation of the next AoIs.
        id_counter += len(local_sub_ids)

    interesting_subsets = np.array(interesting_subsets)

    # Compute the average speed of each of the analyzed points.
    distance_per_frame = distance / visible_counter

    # Filter the data from the first frame so that only the indexes of the test_subset_list are considered
    found_array_f0 = found_array_f0[test_subsets_list]
    coordinates_f0 = coordinates_f0[test_subsets_list]
    xyz_sigmas_f0 = xyz_sigmas_f0[test_subsets_list]
    aoi_number_f0 = aoi_number_f0[test_subsets_list]
    index_in_aoi_f0 = index_in_aoi_f0[test_subsets_list]
    found_indices_f0 = np.nonzero(found_array_f0 == 1)[0]

    # Compute the average speed and position of every AoI. This information will be used to determine where on the
    # rotor the AoI is located.
    mean_speed_array = np.empty((len(available_aoi_ids)))
    mean_position_array = np.empty((len(available_aoi_ids), 3))
    for aoi_index in available_aoi_ids:
        # Get the indices of the points located within the current AoI and are visible.
        indices_for_aoi = np.nonzero(aoi_number_f0 == aoi_index)[0]

        # Extract the speeds and position of the relevant points.
        distance_per_frame_aoi = distance_per_frame[indices_for_aoi]
        positions_in_aoi = coordinates_f0[indices_for_aoi]

        # Compute the average speed and position of the AoI.
        mean_speed_aoi = np.mean(distance_per_frame_aoi)
        mean_position_aoi = np.mean(positions_in_aoi, axis=0)

        # Add the computed mean speed and position values to the corresponding array for the current AoI.
        mean_speed_array[aoi_index] = mean_speed_aoi
        mean_position_array[aoi_index] = mean_position_aoi

    # Get the indexes of the AoIs with the smallest speed values.
    aoi_ids_near_center = np.argsort(mean_speed_array)[:N_MARKED_BLADES]

    # Determine which AoI belongs to blade A using its averaged coordinates.
    idx_bladeA = np.argmax(mean_position_array[aoi_ids_near_center, 1])
    idx_bladeB = np.argmin(mean_position_array[aoi_ids_near_center, 0])
    idx_bladeC = np.argmax(mean_position_array[aoi_ids_near_center, 0])

    # Re-arrange the array based on the found indices.
    aoi_ids_near_center = aoi_ids_near_center[[idx_bladeA, idx_bladeB, idx_bladeC]]

    # Store all the points that belong to the innermost AoIs (this will be used for visualization).
    indices_of_inner_subsets = np.array([], dtype=int)
    for aoi_id in aoi_ids_near_center:
        indices_of_inner_subsets = np.append(
            indices_of_inner_subsets, np.nonzero(aoi_number_f0 == aoi_id)[0]
        )

    # Determine the blade each AoI belongs to. For each AoI the distances between its mean location and
    # those of the AoIs closest to the rotor hub are computed. The smallest distance gives away which blade the AoI
    # belongs to.
    blade_number_of_aoi = np.empty((len(available_aoi_ids)))
    for aoi_id in available_aoi_ids:
        blade_number_of_aoi[aoi_id] = np.argmin(
            np.linalg.norm(
                mean_position_array[aoi_id] - mean_position_array[aoi_ids_near_center],
                axis=1,
            )
        )

    # Create a list that contains the position of each of the AoIs within their corresponding rotor blade. The
    # innermost AoI always has the index 0.
    aoi_to_blade_aoi = np.array([])
    for aoi_id in available_aoi_ids:
        blade_id = blade_number_of_aoi[aoi_id]
        aoi_to_blade_aoi = np.append(
            aoi_to_blade_aoi,
            np.searchsorted(
                np.sort(mean_speed_array[np.nonzero(blade_number_of_aoi == blade_id)]),
                mean_speed_array[aoi_id],
            ),
        )

    # Plot a diagram with the obtained information.
    blade_name_list = ["A", "B", "C"]

    fig1 = plt.figure(figsize=(10, 10))
    ax1 = plt.axes(projection="3d")
    ax1.grid()
    ax1.scatter(
        coordinates_f0.T[0],
        coordinates_f0.T[1],
        coordinates_f0.T[2],
        c="b",
        alpha=0.25,
        s=10,
    )
    ax1.scatter(
        coordinates_f0[index_least_movement].T[0],
        coordinates_f0[index_least_movement].T[1],
        coordinates_f0[index_least_movement].T[2],
        c="g",
        s=180,
        label="Rotor Path Computation Point",
    )
    ax1.scatter(
        coordinates_f0[index_most_movement].T[0],
        coordinates_f0[index_most_movement].T[1],
        coordinates_f0[index_most_movement].T[2],
        c="r",
        s=80,
        label="Blade Tips",
    )
    ax1.scatter(
        coordinates_f0[indices_of_inner_subsets].T[0],
        coordinates_f0[indices_of_inner_subsets].T[1],
        coordinates_f0[indices_of_inner_subsets].T[2],
        c="y",
        s=30,
        label="Blade Roots",
    )
    ax1.scatter(
        coordinates_f0[interesting_subsets].T[0],
        coordinates_f0[interesting_subsets].T[1],
        coordinates_f0[interesting_subsets].T[2],
        c="m",
        s=80,
        label="Good Points",
    )
    ax1.scatter(
        mean_position_array.T[0],
        mean_position_array.T[1],
        mean_position_array.T[2],
        c="cyan",
        s=80,
        label="AoI Average Location",
    )
    for aoi_id in available_aoi_ids:
        ax1.text(
            mean_position_array[aoi_id, 0],
            mean_position_array[aoi_id, 1],
            mean_position_array[aoi_id, 2],
            "{0}: {1}".format(
                blade_name_list[int(blade_number_of_aoi[aoi_id])],
                round(aoi_to_blade_aoi[aoi_id]),
            ),
            size=10,
            zorder=1,
            color="k",
        )
    ax1.set_aspect("equal")
    ax1.set_title("Found Points")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("z")
    ax1 = plt.gca()
    ax1.legend()
    ax1.set_aspect("equal", adjustable="box")

    # ------------------------------------------------------------------------------------------------------------------
    # Calculate the pitch rotation matrices for the blades for each frame
    # ------------------------------------------------------------------------------------------------------------------

    if BLADE_PITCH_CORR_FLAG:
        pitch_corrected_dir = os.path.join(out_file_dir, "woPitch")
        if not os.path.isdir(pitch_corrected_dir):
            os.mkdir(pitch_corrected_dir)

        pitch_angle_file = easygui.fileopenbox("Select the .mat file with the pitch angle time-series:")
        pitch_angle_data = scipy.io.loadmat(pitch_angle_file)
        pitch_angle_data = pitch_angle_data["pitch_wea"].flatten()

        if SUBSET_FLAG:
            pitch_angle_data = pitch_angle_data[:subset_size]
        else:
            pass

        pitch_angle_data = pitch_angle_data - pitch_angle_data[0]

        file_path_queue = Queue(maxsize=30)

        put_to_queue_process = Process(
            target=put_to_queue, args=(out_file_list, file_path_queue, N_PROCESSES)
        )
        put_to_queue_process.start()

        # Create Semaphore object to monitor the processing progress.
        # semaphore = Semaphore(0)

        workers = []
        for _ in range(N_PROCESSES):
            worker = Process(
                target=correct_pitch_in_out_file,
                args=(
                    file_path_queue,
                    pitch_angle_data,
                    aoi_ids_near_center,
                    blade_name_list,
                    blade_number_of_aoi,
                    pitch_corrected_dir,
                ),
            )
            worker.start()
            workers.append(worker)

        put_to_queue_process.join()
        for worker in workers:
            worker.join()

        wo_pitch_out_file_list = sorted(glob.glob(pitch_corrected_dir + "/*.out"))

        print("\r", "Step 1.5/5: Remove pitch angle from the individual blades... 100 % ")
    else:
        wo_pitch_out_file_list = out_file_list

    # ------------------------------------------------------------------------------------------------------------------
    # Divide the recording into sections of constant yaw
    # ------------------------------------------------------------------------------------------------------------------

    banded_indices = []
    if HYBRID_YAW_CORR_FLAG:
        yaw_angle_file = easygui.fileopenbox("Select the .mat file with the yaw angle time-series:")
        yaw_angle_data = scipy.io.loadmat(yaw_angle_file)
        yaw_angle_data = yaw_angle_data["yaw_wea"].flatten()
        yaw_angle_data = yaw_angle_data - yaw_angle_data[0]

        if SUBSET_FLAG:
            yaw_angle_data = yaw_angle_data[:subset_size]
        else:
            pass

        # yaw_angle_data = np.zeros(len(out_file_list))

        yaw_band_list = find_all_yaw_bands(yaw_angle_data)
        if not yaw_band_list:
            yaw_band_list = [(0, len(out_file_list) - 1, 0.0)]

        print("\r", f"Step 1.75/5: Found {len(yaw_band_list)} yaw angle bands (min_len={180}, margin=+-{0.1} deg):")
        for idx, (b_start, b_end, b_mean) in enumerate(yaw_band_list):
            b_end_clamped = min(b_end, n_frames - 1)
            print(f"  Yaw Angle Band {idx}: frames {b_start}..{b_end_clamped} (n={b_end_clamped - b_start + 1}), mean={b_mean:.3f} deg")
            banded_indices.extend(np.arange(b_start, b_end_clamped + 1).tolist())

    else:
        yaw_band_list = [(0, len(out_file_list) - 1, 0.0)]

    banded_mask = np.zeros(n_frames, dtype=bool)
    for b_start, b_end, _ in yaw_band_list:
        b_end_clamped = min(b_end, n_frames - 1)
        if b_start <= b_end_clamped:
            banded_mask[b_start:b_end_clamped + 1] = True
    transition_frame_indices = np.flatnonzero(~banded_mask)

    # ------------------------------------------------------------------------------------------------------------------
    # Compute the reference circle
    # ------------------------------------------------------------------------------------------------------------------

    print("\r", "Step 2/5: Create circle... ", end="")

    # Initialize the multiprocessing class instances needed for reading the point-cloud data to compute the averaged circle.
    shared_mem = SharedMemory([found_array_f0[[0]], coordinates_f0[[0]]])
    file_path_queue = Queue(maxsize=30)

    put_to_queue_process = Process(
        target=put_to_queue, args=(out_file_list, file_path_queue, N_PROCESSES)
    )
    put_to_queue_process.start()

    workers = []
    for _ in range(N_PROCESSES):
        worker = Process(
            target=read_file_point_loop,
            args=(file_path_queue, shared_mem, test_subsets_list[index_least_movement]),
        )
        worker.start()
        workers.append(worker)

    # Pre-allocate an array where the point's coordinates in every frame should be stored. If the chosen point is not
    # visible in a certain frame, nothing is stored.
    coordinates_pt_trckd = np.full((len(out_file_list), 3), np.nan, dtype=float)
    file_counter = 0
    not_found_counter = 0

    # Store the point's coordinates for each .out file contained in the folder
    for out_file in out_file_list:
        found_array, real_points = shared_mem.get()
        if found_array[0] == 1:
            coordinates_pt_trckd[file_counter] = real_points.copy()
        else:
            not_found_counter += 1
        file_counter = file_counter + 1
        print(
            "\r",
            "Step 2/5: Create circle... ",
            int((file_counter / len(out_file_list)) * 100),
            "%",
            end="",
        )

    put_to_queue_process.join()
    for worker in workers:
        worker.join()

    print("\r", "Step 2/5: Create circle...  100 % ")

    print("\r", "Step 3/5: Calculate circle...", end="")

    # FRAME 0: Start by using the innermost points to estimate the orientation of the rotor on the first frame by first
    # calculating the radius to the root AoIs.
    hub_aoi_rad = np.mean(
        np.linalg.norm(
            mean_position_array[aoi_ids_near_center]
            - np.mean(coordinates_f0[indices_of_inner_subsets], axis=0),
            axis=1,
        )
    )

    initial_guess = geom3d.Circle3D(
        np.mean(coordinates_f0[indices_of_inner_subsets], axis=0),
        [1, 0, 0],
        hub_aoi_rad,
    )
    circle_f0 = fit3d.circle3D_fit(
        coordinates_f0[indices_of_inner_subsets],
        initial_guess=initial_guess,
    )

    # Store the obtained values in mutable containers.
    circle_center_f0 = circle_f0.center
    circle_direction_f0 = circle_f0.direction

    # Full-dataset circle fit for SchlagSchwenk / reference alignment (isolated from HYBRID_YAW_CORR_FLAG).
    circle_center_full, circle_dir_full, ave_rotmat_full_base, circle_direction_f0 = fit_circle_and_rotmat(
        coordinates_pt_trckd, circle_direction_f0, x_axis_alignment=1
    )

    circle_center_list = []
    circle_dir_list = []
    ave_rotation_matrix_list = []

    for yaw_band in yaw_band_list:
        # AVERAGED: Slice the array to only consider the length of the array with valid coordinate values.
        b_start = min(yaw_band[0], n_frames - 1)
        b_end = min(yaw_band[1], n_frames - 1)
        pts_band = coordinates_pt_trckd[b_start:b_end + 1]
        c_center, c_dir, c_rot, circle_direction_f0 = fit_circle_and_rotmat(
            pts_band, circle_direction_f0, x_axis_alignment=1
        )
        circle_center_list.append(c_center)
        circle_dir_list.append(c_dir)
        ave_rotation_matrix_list.append(c_rot)

    # Plot the computed geometries (i.e. the averaged circle and that of the first frame).
    fig2 = plt.figure(figsize=(10, 10))
    ax2 = plt.axes(projection="3d")
    ax2.grid()
    ax2.scatter(coordinates_pt_trckd.T[0], coordinates_pt_trckd.T[1], coordinates_pt_trckd.T[2])
    # ax2.scatter(coordinates_f0.T[0], coordinates_f0.T[1], coordinates_f0.T[2])
    ax2.set_aspect("equal")
    ax2.set_title("Average and First Frame Circle")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_zlabel("z")
    # ax2.legend()
    ax2 = plt.gca()

    # ------------------------------------------------------------------------------------------------------------------
    # Calculate needed rotation matrices and compute the corresponding transformations
    # ------------------------------------------------------------------------------------------------------------------

    # Center and rotate the found rotor points so the rotor is on the y-z plane.
    coordinates_temp = np.matmul(
        ave_rotmat_full_base, (coordinates_pt_trckd - circle_center_full).T
    ).T
    valid_temp = coordinates_temp[~np.isnan(coordinates_temp).any(axis=1)]

    # TODO: Verify that the obtained rotation is in the correct direction (this is probably not needed anymore).
    direction_array = np.zeros((max(len(valid_temp) - 1, 1)), np.int8)
    for i in range(len(valid_temp) - 1):
        pt = valid_temp[i]
        v0 = pt - valid_temp[i - 1]
        c = np.cross(pt, v0)
        direction_array[i] = -1 if c[0] < 0 else 1

    if np.mean(direction_array > 0):
        x_axis_alignment = 1
    else:
        x_axis_alignment = -1

    # Invert the x-axis if the rotation direction was found to be incorrect.
    ave_rotmat_full_base = calculate_circle_rotation_matrix(circle_dir_full, x_axis_alignment)
    for idx, c_dir in enumerate(circle_dir_list):
        ave_rotation_matrix_list[idx] = calculate_circle_rotation_matrix(c_dir, x_axis_alignment)

    # Calculate the needed rotation around the x-axis, so that Blade A is always at 12:00.
    most_moved_point = np.dot(
        ave_rotmat_full_base, (coordinates_f0[index_most_movement] - circle_center_full).T
    ).T
    most_moved_point_blade = blade_number_of_aoi[aoi_number_f0[index_most_movement]]

    diff = most_moved_point / np.linalg.norm(
        most_moved_point
    )  # TODO: maybe call function instead of repeating this code section.
    x0 = diff[2]
    x1 = diff[1]
    if x0 > 0:
        angle = math.degrees(math.asin(x1))
    else:
        angle = 360 - math.degrees(math.asin(x1))
        angle += 180
    angle += -120 * most_moved_point_blade

    x_rot_angle = math.radians(angle)
    rot_x = np.array(
        [
            [1, 0, 0],
            [0, np.cos(x_rot_angle), -np.sin(x_rot_angle)],
            [0, np.sin(x_rot_angle), np.cos(x_rot_angle)],
        ]
    )

    ave_rotation_matrix_full = np.matmul(rot_x, ave_rotmat_full_base)

    for idx, ave_rotation_matrix in enumerate(ave_rotation_matrix_list):
        ave_rotation_matrix_list[idx] = np.matmul(rot_x, ave_rotation_matrix)

    print("\r", "Step 3/5: Calculate circle...  100 %")

    # ------------------------------------------------------------------------------------------------------------------
    # Calculate rotation matrices based on individual circles
    # ------------------------------------------------------------------------------------------------------------------

    failed_list = []
    rotation_matrix_list = []
    indiv_center_list = []
    translation_vector_list = np.tile(-np.asarray(circle_center_full, dtype=float), (n_frames, 1))

    if HYBRID_YAW_CORR_FLAG:
        shared_mem = SharedMemory([ave_rotation_matrix_list[0], np.zeros(3, dtype=float)])

        file_path_queue = Queue(maxsize=30)

        put_to_queue_process = Process(
            target=put_to_queue, args=(out_file_list, file_path_queue, N_PROCESSES)
        )
        put_to_queue_process.start()

        workers = []
        for _ in range(N_PROCESSES):
            worker = Process(
                target=calculate_indiv_yaw_rotmat,
                args=(
                    file_path_queue,
                    shared_mem,
                    test_subsets_list,
                    indices_of_inner_subsets,
                    rot_x,
                    mean_position_array,
                    aoi_ids_near_center,
                    out_file_list,
                    banded_indices,
                ),
            )
            worker.start()
            workers.append(worker)

        for _ in range(len(out_file_list)):
            rot_curr, center_curr = shared_mem.get()
            rotation_matrix_list.append(rot_curr)
            indiv_center_list.append(center_curr)

        put_to_queue_process.join()
        for worker in workers:
            worker.join()

        rotation_matrix_list = [
            ave_rotation_matrix_full if (np.ndim(m) != 2 or np.isnan(m).any()) else m
            for m in rotation_matrix_list
        ]

        # Transition frames: use individually fitted circle centers where valid.
        for frame_idx, center_curr in enumerate(indiv_center_list):
            if np.ndim(center_curr) == 1 and len(center_curr) == 3 and not np.isnan(center_curr).any():
                translation_vector_list[frame_idx] = -np.asarray(center_curr, dtype=float)

        # Banded frames: use per-band rotation matrix and per-band circle center.
        for idx, ave_rotation_matrix in enumerate(ave_rotation_matrix_list):
            yaw_band_start, yaw_band_end, _ = yaw_band_list[idx]
            yaw_band_end_clamped = min(yaw_band_end, n_frames - 1)
            rotation_matrix_list[yaw_band_start:yaw_band_end_clamped + 1] = [ave_rotation_matrix] * (
                yaw_band_end_clamped - yaw_band_start + 1
            )
            band_center = np.asarray(circle_center_list[idx], dtype=float)
            if band_center.shape == (3,) and not np.isnan(band_center).any():
                translation_vector_list[yaw_band_start:yaw_band_end_clamped + 1] = -band_center

        rotation_matrix_list = np.array(rotation_matrix_list)
        # circle_center = circle_center_f0

        print("\r", "Step 3.5/5: Calculate individual rotation matrices to correct yaw...  100 %")

    else:
        rotation_matrix_list = np.array([ave_rotation_matrix_full] * len(out_file_list))

    rotation_matrix_f0 = ave_rotation_matrix_full  # rotation_matrix_list[0]

    # Rotate the points obtained from all the frame to visualize them.
    coordinates_pt_trckd = np.dot(
        ave_rotation_matrix_full, (coordinates_pt_trckd - circle_center_full).T
    ).T

    # Plot the reference circles after applying the coordinate transformations.
    fig3 = plt.figure(figsize=(10, 10))
    ax3 = plt.axes(projection="3d")
    ax3.grid()
    ax3.scatter(
        coordinates_pt_trckd.T[0], coordinates_pt_trckd.T[1], coordinates_pt_trckd.T[2], label="Point Cloud"
    )
    ax3.set_title("Circular Path Used for the Coordinate Transformation")
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")
    ax3.set_zlabel("z")
    ax3 = plt.gca()
    ax3.legend()
    ax3.set_aspect("equal")

    # ------------------------------------------------------------------------------------------------------------------
    # Find a pair of points for each AoI for the torsion calculation
    # ------------------------------------------------------------------------------------------------------------------

    # Torsion pair selection of the parameter study (identical to coordsysalign/torsion_fns.py of run S1). It is defined
    # here, so the result does not depend on which torsion_fns.py is in the coordsysalign folder.
    def select_torsion_pairs(
            local_coords,
            sigma,
            visible_count,
            n_pairs,
            dz_max=None,
            dz_ref=20.0,
            exp_dz=2.0,
            exp_dy=2.0,
            exp_sigma=8.0,
    ):
        """
        Select disjoint point pairs for the torsion calculation within one AoI.

        The coordinates must be given in the blade-local system (blade at 12 o'clock):
        z along the blade axis (radial), y in chord direction.

        Cost of a pair (smaller is better):
            geom = (1 + (|dz| / dz_ref) ** exp_dz) / (|dy| + 1) ** exp_dy
            unc  = (sigma_i + 1) ** exp_sigma + (sigma_j + 1) ** exp_sigma
            vis  = 2 * max(visible_count) / (visible_count_i + visible_count_j)
            cost = geom * unc * vis

        Pairs are assigned greedily in ascending order of cost. Every point is used
        at most once.

        Parameters
        ----------
        local_coords : (n, 3) array
            Candidate coordinates in the blade-local system [mm].
        sigma : (n,) array
            Uncertainty per candidate, e.g. mean |sigma_xyz| over the whole series [mm].
        visible_count : (n,) array
            Number of frames in which each candidate was visible.
        n_pairs : int
            Number of pairs to select.
        dz_max : float or None
            Hard limit for the radial offset |dz| [mm]. None disables the limit.
        dz_ref : float
            Radial offset [mm] at which the geometry term is doubled.
        exp_dz : float
            Exponent of the radial penalty. Larger values punish |dz| > dz_ref harder.
        exp_dy : float
            Exponent of the chord distance. The old cost function corresponds to 1.
        exp_sigma : float
            Exponent of the uncertainty term. The old cost function used 8.

        Returns
        -------
        pairs : (m, 2) int array
            Local indices into local_coords, sorted by ascending cost (m <= n_pairs).
        costs : (m,) float array
        dz : (m,) float array
            Radial offset of each selected pair [mm].
        dy : (m,) float array
            Chord distance of each selected pair [mm].
        """
        local_coords = np.asarray(local_coords, float)
        sigma = np.asarray(sigma, float)
        visible_count = np.asarray(visible_count, float)

        n = len(local_coords)
        empty = (np.empty((0, 2), int), np.empty(0), np.empty(0), np.empty(0))
        if n < 2:
            return empty

        ii, jj = np.triu_indices(n, k=1)
        dz = np.abs(local_coords[ii, 2] - local_coords[jj, 2])

        # Apply the hard limit first to keep the pair arrays small.
        if dz_max is not None:
            keep = dz <= dz_max
            ii, jj, dz = ii[keep], jj[keep], dz[keep]
            if len(ii) == 0:
                return empty

        dy = np.abs(local_coords[ii, 1] - local_coords[jj, 1])

        w_sigma = (sigma + 1.0) ** exp_sigma
        cost = (1.0 + (dz / dz_ref) ** exp_dz) / (dy + 1.0) ** exp_dy
        cost *= w_sigma[ii] + w_sigma[jj]
        cost *= 2.0 * np.max(visible_count) / (visible_count[ii] + visible_count[jj])

        order = np.argsort(cost, kind="stable")
        used = np.zeros(n, bool)
        selected = []
        for k in order:
            a, b = ii[k], jj[k]
            if used[a] or used[b]:
                continue
            used[a] = used[b] = True
            selected.append(k)
            if len(selected) == n_pairs:
                break

        selected = np.array(selected, int)
        pairs = np.column_stack((ii[selected], jj[selected]))
        return pairs, cost[selected], dz[selected], dy[selected]

    print(
        "\r",
        "Step 4/5: Search points for the rotor blade torsion calculation...",
        end="",
    )

    # Center and rotate the coordinate points of all the points read from the first .out file.
    coordinates_f0 = np.dot(
        ave_rotation_matrix_full, (coordinates_f0 - circle_center_full).T
    ).T

    # Rotate the coordinates of the AoIs mean position using the first frame rotation matrix.
    mean_position_array = np.dot(
        rotation_matrix_f0, (mean_position_array - circle_center_full).T
    ).T

    # Create an 3D array where you will store the rotation matrices around the x-axis for each individual AoI.
    rotation_matrix_for_aoi = np.empty((len(available_aoi_ids), 3, 3), float)
    for aoi_id in available_aoi_ids:
        # Outermost AoI of the same blade (maximum taken per blade, so blades may have different AoI counts).
        same_blade = blade_number_of_aoi == blade_number_of_aoi[aoi_id]
        index_highest_point_on_blade = np.nonzero(
            same_blade & (aoi_to_blade_aoi == np.max(aoi_to_blade_aoi[same_blade]))
        )[0][0]
        rotation_matrix_for_aoi[aoi_id] = find_x_rotation_matrix(
            mean_position_array[index_highest_point_on_blade]
        )

    # Extract the information of each AoI and determine what points are the best to calculate the blade torsion.
    found_indices = np.nonzero(found_array_f0 == 1)[0]

    index_array = np.empty((len(available_aoi_ids), 2 * N_TOR_POINT_PAIRS), int)
    tor_pair_ratio = np.empty((len(available_aoi_ids), N_TOR_POINT_PAIRS))  # signed dz/dy per pair, column k = Tor_k
    pair_info_rows = []
    tor_pair_stats = []
    for aoi_index in available_aoi_ids:
        # Candidates of the current AoI in the blade-local system (blade at 12 o'clock: z radial, y chord).
        indices_for_aoi = np.nonzero(aoi_number_f0 == aoi_index)[0]
        indices_for_aoi_inter = np.intersect1d(indices_for_aoi, found_indices)
        local_coordinates_for_aoi = np.dot(
            rotation_matrix_for_aoi[aoi_index], coordinates_f0[indices_for_aoi_inter].T
        ).T

        # Disjoint pairs, sorted by ascending cost. Uncertainty averaged over the whole series.
        local_pairs, costs, _, _ = select_torsion_pairs(
            local_coordinates_for_aoi,
            sigma_mean[indices_for_aoi_inter],
            n_visible[indices_for_aoi_inter],
            N_TOR_POINT_PAIRS,
            dz_max=TOR_DZ_MAX,
            dz_ref=TOR_DZ_REF,
            exp_dz=TOR_EXP_DZ,
            exp_dy=TOR_EXP_DY,
            exp_sigma=TOR_EXP_SIGMA,
        )
        assert len(local_pairs) == N_TOR_POINT_PAIRS, (
            f"AoI {aoi_index}: only {len(local_pairs)} of {N_TOR_POINT_PAIRS} disjoint pairs found "
            f"({len(indices_for_aoi_inter)} candidates). Relax TOR_DZ_MAX or reduce SUBSET_STEP."
        )

        # Map the local candidate indices to the test_subsets index space.
        pairs = indices_for_aoi_inter[local_pairs]

        # P1 = point with the smaller azimuth angle atan2(y, z). The wrapped difference keeps the order
        # consistent for all blades, also near 3 and 9 o'clock.
        psi_pair = np.arctan2(coordinates_f0[pairs, 1], coordinates_f0[pairs, 2])
        swap = np.angle(np.exp(1j * (psi_pair[:, 1] - psi_pair[:, 0]))) < 0
        pairs[swap] = pairs[swap][:, ::-1]
        local_pairs[swap] = local_pairs[swap][:, ::-1]

        index_array[aoi_index] = pairs.flatten()

        # Geometry of the selected pairs in the blade-local system (signed, P2 - P1).
        p1_loc = local_coordinates_for_aoi[local_pairs[:, 0]]
        p2_loc = local_coordinates_for_aoi[local_pairs[:, 1]]
        dz_signed = p2_loc[:, 2] - p1_loc[:, 2]
        dy_signed = p2_loc[:, 1] - p1_loc[:, 1]
        tor_pair_ratio[aoi_index] = dz_signed / dy_signed

        # Chord position of P1 and P2 relative to the extent of the candidates in the AoI (0 = edge at the
        # smaller y, 1 = opposite edge), and the pair midpoint in the blade-local system.
        y_min, y_max = np.min(local_coordinates_for_aoi[:, 1]), np.max(local_coordinates_for_aoi[:, 1])
        y_rel_p1 = (p1_loc[:, 1] - y_min) / (y_max - y_min)
        y_rel_p2 = (p2_loc[:, 1] - y_min) / (y_max - y_min)
        y_mid = 0.5 * (p1_loc[:, 1] + p2_loc[:, 1])
        z_mid = 0.5 * (p1_loc[:, 2] + p2_loc[:, 2])

        for k in range(N_TOR_POINT_PAIRS):
            pair_info_rows.append(
                {
                    "Run": TOR_RUN_NAME,
                    "Blade": blade_name_list[int(blade_number_of_aoi[aoi_index])],
                    "Blade_ID": int(blade_number_of_aoi[aoi_index]),
                    "AOI_in_blade": int(aoi_to_blade_aoi[aoi_index]),
                    "AOI_ID": int(aoi_index),
                    "Tor_k": k,
                    "cost": costs[k],
                    "dz_mm": dz_signed[k],
                    "dy_mm": dy_signed[k],
                    "dz_dy": tor_pair_ratio[aoi_index, k],
                    "y_mid_mm": y_mid[k],
                    "z_mid_mm": z_mid[k],
                    "y_rel_P1": y_rel_p1[k],
                    "y_rel_P2": y_rel_p2[k],
                    "sigma_P1_mm": sigma_mean[pairs[k, 0]],
                    "sigma_P2_mm": sigma_mean[pairs[k, 1]],
                    "n_visible_P1": int(n_visible[pairs[k, 0]]),
                    "n_visible_P2": int(n_visible[pairs[k, 1]]),
                }
            )

        tor_pair_stats.append(
            (
                aoi_index,
                np.max(np.abs(dz_signed)),
                np.median(np.abs(dz_signed)),
                np.min(np.abs(dy_signed)),
                np.median(np.abs(dy_signed)),
                np.mean(tor_pair_ratio[aoi_index]),
            )
        )

        print(
            "\r",
            "Step 4/5: Search points for rotor blade torsion calculation...",
            int((aoi_index / len(available_aoi_ids)) * 100),
            "%",
            end="",
        )

    print("\r", "Step 4/5: Search points for rotor blade torsion calculation...  100 %")

    print("   AoI | |dz| max | |dz| med | |dy| min | |dy| med |  mean dz/dy")
    for aoi_id, dz_max_, dz_med, dy_min, dy_med, r_mean in tor_pair_stats:
        print(f"  {aoi_id:4d} | {dz_max_:8.1f} | {dz_med:8.1f} | {dy_min:8.0f} | {dy_med:8.0f} | {r_mean:+11.5f}")

    fig4 = plt.figure(figsize=(10, 10))
    ax4 = plt.axes()
    ax4.grid()
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for aoi_index in range(len(available_aoi_ids)):
        c_i = 0
        for i in range(0, len(index_array[aoi_index]), 2):
            index_start = index_array[aoi_index, i]
            index_end = index_array[aoi_index, i + 1]

            color = colors[c_i % 10]

            ax4.plot([coordinates_f0[index_start][1], coordinates_f0[index_end][1]],
                     [coordinates_f0[index_start][2], coordinates_f0[index_end][2]], label=None, color=color)
            ax4.scatter([coordinates_f0[index_start][1]],
                        [coordinates_f0[index_start][2]], s=80, marker="o", color=color)
            ax4.scatter([coordinates_f0[index_end][1]],
                        [coordinates_f0[index_end][2]], s=80, marker="x", color=color)
            c_i += 1
    ax4.scatter(coordinates_f0[found_indices].T[1], coordinates_f0[found_indices].T[2], c='b',
                alpha=.35, s=5)

    handles, labels = ax4.get_legend_handles_labels()
    ax4.legend(handles[1:2], labels[1:2])

    ax4.set_title("Points used for Torsion Calculation")
    ax4.set_xlabel("y")
    ax4.set_ylabel("z")
    ax4.set_aspect("equal")

    # ------------------------------------------------------------------------------------------------------------------
    # Save the transformed .out files into the previously created folders.
    # ------------------------------------------------------------------------------------------------------------------

    # The complete datapoints from the first frame are re-read.
    found_array_f0, coordinates_f0, xyz_sigmas_f0, aoi_number_f0, _ = read_file(
        out_file_list[0], None
    )

    indices_of_inner_subsets = np.array([], dtype=int)
    for aoi_id in aoi_ids_near_center:
        indices_of_inner_subsets = np.append(
            indices_of_inner_subsets, np.nonzero(aoi_number_f0 == aoi_id)[0]
        )

    found_array_first_frame = found_array_f0[indices_of_inner_subsets]
    coordinates_first_frame = coordinates_f0[indices_of_inner_subsets]
    coordinates_first_frame = np.dot(
        rotation_matrix_f0, (coordinates_first_frame - circle_center_full).T
        # FIXME TODO: Aquí también cambié el circle center (now using full-dataset circle_center_full)
    ).T

    print("\r", "Step 5/5: Store adjusted measurement points...", end="")

    # Show a 2D image with the named AoIs.
    two_d_coordinates = read_file_mean_aoi_pos_2d(out_file_list[0])
    fig5, ax5 = plt.subplots()
    ax5.scatter(
        two_d_coordinates.T[0],
        np.max(two_d_coordinates.T[1]) - two_d_coordinates.T[1],
    )
    plt.title("Found AoI in the Reference Frame (Frame 0)")
    for aoi_id in range(len(two_d_coordinates)):
        annotation = "Blade {0}/{1} - AoI: {2}".format(
            blade_name_list[int(blade_number_of_aoi[aoi_id])],
            int(blade_number_of_aoi[aoi_id]),
            int(aoi_to_blade_aoi[aoi_id]),
        )

        ax5.annotate(
            annotation,
            (
                two_d_coordinates.T[0][aoi_id],
                np.max(two_d_coordinates.T[1]) - two_d_coordinates.T[1][aoi_id],
            ),
        )

    # If not existent already, create the folders needed to store the processed .out files.
    if SAVE_OUTPUT_FLAG:
        if not os.path.isdir(out_file_dir + "/koordNachGL/"):
            os.mkdir(out_file_dir + "/koordNachGL/")
        if not os.path.isdir(out_file_dir + "/koordNachGL_noRot/"):
            os.mkdir(out_file_dir + "/koordNachGL_noRot/")

    if not os.path.isdir(out_file_dir + "/SchlagSchwenk/"):
        os.mkdir(out_file_dir + "/SchlagSchwenk/")
    if not os.path.isdir(out_file_dir + "/Torsion/"):
        os.mkdir(out_file_dir + "/Torsion/")

    output_path1 = out_file_dir + "/koordNachGL/"
    output_path2 = out_file_dir + "/koordNachGL_noRot/"
    output_path3 = out_file_dir + "/SchlagSchwenk/"
    output_path4 = out_file_dir + "/Torsion/"

    # Store the settings, the used coordsysalign modules and the geometry of the selected pairs. pair_info.csv has the
    # format of the parameter study and can be compared directly with Torsion_S1/pair_info.csv.
    with open(output_path4 + "params.txt", "w") as f:
        f.write(
            f"RUN_NAME={TOR_RUN_NAME}\n"
            f"TOR_DZ_REF={TOR_DZ_REF}\nTOR_EXP_DZ={TOR_EXP_DZ}\nTOR_EXP_DY={TOR_EXP_DY}\n"
            f"TOR_EXP_SIGMA={TOR_EXP_SIGMA}\nTOR_DZ_MAX={TOR_DZ_MAX}\n"
            f"INDIV_FRAME_ROTMAT_FLAG={HYBRID_YAW_CORR_FLAG}\nBLADE_PITCH_CORR_FLAG={BLADE_PITCH_CORR_FLAG}\n"
            f"SUBSET_STEP={SUBSET_STEP}\nN_TOR_POINT_PAIRS={N_TOR_POINT_PAIRS}\n"
            f"n_frames={n_frames}\nout_file_dir={out_file_dir}\n"
        )
        for module_fn in (process_out_files_mult_point_tor, find_x_rotation_matrix):
            module_file = inspect.getsourcefile(module_fn)
            with open(module_file, "rb") as module_f:
                module_md5 = hashlib.md5(module_f.read()).hexdigest()
            f.write(f"{module_fn.__module__}: md5={module_md5} file={module_file}\n")
    np.save(output_path4 + "tor_pair_ratio.npy", tor_pair_ratio)
    pd.DataFrame(pair_info_rows).to_csv(output_path4 + "pair_info.csv", sep=";", decimal=",", index=False)

    # Export only the transition yaw frame indices.
    pd.DataFrame({"frame_index": transition_frame_indices.astype(int)}).to_csv(
        output_path4 + "yaw_transition_frames.csv",
        index=False,
    )

    # Store for each AoI a single point in a separate in a .csv file.

    interesting_subsets_id_vicpy = np.empty((len(interesting_subsets), 2 * N_TOR_POINT_PAIRS + 1), int)
    interesting_subsets_id_vicpy[:, 0] = index_in_aoi_f0[interesting_subsets]
    interesting_subsets_id_vicpy[:, 1] = index_in_aoi_f0[index_array[:, 0]]
    interesting_subsets_id_vicpy[:, 2] = index_in_aoi_f0[index_array[:, 1]]

    for i in range(0, 2 * N_TOR_POINT_PAIRS, 2):
        interesting_subsets_id_vicpy[:, i + 1] = index_in_aoi_f0[index_array[:, i]]
        interesting_subsets_id_vicpy[:, i + 2] = index_in_aoi_f0[index_array[:, i + 1]]

    position_of_interesting_points_2d = read_file_pos_2d_at_index(
        out_file_list[0], interesting_subsets_id_vicpy[:, 0]
    )

    # Initiate the needed multiprocessing instances to process and store the .out files.
    shared_mem = SharedMemory(
        [
            np.empty(
                (
                    len(interesting_subsets_id_vicpy),
                    2 * N_TOR_POINT_PAIRS + 1,
                    len(variables_export_name_out_file),
                ),
                np.float32,
            )
        ]
    )

    file_path_queue = Queue(maxsize=30)

    put_to_queue_process = Process(
        target=put_to_queue, args=(out_file_list, file_path_queue, N_PROCESSES)
    )
    put_to_queue_process.start()

    # Create Semaphore object to monitor the processing progress.
    semaphore = Semaphore(0)

    # Updated coordsysalign version with 17 arguments (including rotation_matrix_ave, BLADE_PITCH_CORR_FLAG,
    # wo_pitch_out_file_list, and translation_vector_list).
    assert "translation_vector_list" in inspect.signature(process_out_files_mult_point_tor).parameters, (
        "Imported coordsysalign.process_out_files_mult_point_tor must accept translation_vector_list."
    )
    process_fn_args = (
        file_path_queue,
        output_path1,
        output_path2,
        -circle_center_full,  # FIXME TODO AQUÍ TAMBIÉN CAMBIÉ EL CIRCLE CENTER (now using full-dataset circle_center_full)
        ave_rotation_matrix_full,
        rotation_matrix_list,
        aoi_ids_near_center,
        found_array_first_frame,
        coordinates_first_frame,
        shared_mem,
        interesting_subsets_id_vicpy,
        variables_export_name_out_file,
        BLADE_PITCH_CORR_FLAG,
        wo_pitch_out_file_list,
        N_TOR_POINT_PAIRS,
        SAVE_OUTPUT_FLAG,
        translation_vector_list,
    )

    workers = []
    for _ in range(N_PROCESSES):
        worker = Process(
            target=process_out_files_mult_point_tor,
            args=process_fn_args,
        )
        worker.start()
        workers.append(worker)

    # The points in the interesting_points subset are brought to the 12:00 position and stored in .csv files.
    # TODO: The uncertainty calculation still needs to be updated.
    good_points_data = np.empty(
        (
            len(out_file_list),
            len(available_aoi_ids),
            len(variables_export_name_out_file),
        ),
        float,
    )

    good_points_torsion = np.empty(
        (
            len(out_file_list),
            len(available_aoi_ids),
            2 * N_TOR_POINT_PAIRS,
            len(variables_export_name_out_file),
        ),
        float,
    )

    for file_counter in range(len(out_file_list)):
        data = shared_mem.get()
        data = np.array(data)[0]

        for aoi_id in available_aoi_ids:
            data[aoi_id, 0, 0:3] = np.dot(
                rotation_matrix_for_aoi[aoi_id], data[aoi_id, 0, 0:3].T
            ).T
            data[aoi_id, 0, 3:6] = np.dot(
                rotation_matrix_for_aoi[aoi_id], data[aoi_id, 0, 3:6].T
            ).T

        good_points_data[file_counter] = data[:, 0]
        good_points_torsion[file_counter] = data[:, 1:]

    put_to_queue_process.join()
    for worker in workers:
        worker.join()

    # Store the points in .csv files.
    for i in range(0, 2 * N_TOR_POINT_PAIRS, 2):
        for aoi_id in available_aoi_ids:
            dic, dict1, dict2 = {}, {}, {}
            for var_id in range(1, len(variables_export_name_csv_file)):  # TODO: this should be taken out of the loop
                dic[variables_export_name_csv_file[var_id]] = good_points_data[
                    :, aoi_id, var_id - 1]
                dict1[variables_export_name_csv_file[var_id]] = good_points_torsion[
                    :, aoi_id, i, var_id - 1
                ]
                dict2[variables_export_name_csv_file[var_id]] = good_points_torsion[
                    :, aoi_id, i + 1, var_id - 1
                ]

                df = pd.DataFrame(dic)
                df_1 = pd.DataFrame(dict1)
                df_2 = pd.DataFrame(dict2)
                if not os.path.isdir(output_path4 + "/Tor_" + str(i // 2)):
                    os.mkdir(output_path4 + "/Tor_" + str(i // 2))

                csv_filename1 = (
                        output_path3
                        + "/Blade_"
                        + str(int(blade_number_of_aoi[aoi_id]))
                        + "_AOI_"
                        + str(int(aoi_to_blade_aoi[aoi_id]))
                        + "_"
                        + str(position_of_interesting_points_2d[aoi_id])
                        + ".csv"
                )

                csv_filename2 = (
                        output_path4
                        + "/Tor_"
                        + str(i // 2)
                        + "/Blade_"
                        + str(int(blade_number_of_aoi[aoi_id]))
                        + "_AOI_"
                        + str(int(aoi_to_blade_aoi[aoi_id]))
                        + "_P1.csv"
                )
                csv_filename3 = (
                        output_path4
                        + "/Tor_"
                        + str(i // 2)
                        + "/Blade_"
                        + str(int(blade_number_of_aoi[aoi_id]))
                        + "_AOI_"
                        + str(int(aoi_to_blade_aoi[aoi_id]))
                        + "_P2.csv"
                )
                header_text = (
                        '"B'
                        + str(int(blade_number_of_aoi[aoi_id]))
                        + " AOI"
                        + str(int(aoi_to_blade_aoi[aoi_id]))
                        + '"'
                        + ";" * len(variables_export_name_out_file)
                )

                # Datei öffnen und Text schreiben
                for csv_file_name in [csv_filename1, csv_filename2, csv_filename3]:
                    with open(csv_file_name, "w") as f:
                        f.write(header_text + "\n")
                df.to_csv(
                    csv_filename1,
                    index_label=variables_export_name_csv_file[0],
                    mode="a",
                    index=True,
                    quotechar="'",
                    sep=";",
                    decimal=",",
                )

                df_1.to_csv(
                    csv_filename2,
                    index_label=variables_export_name_csv_file[0],
                    mode="a",
                    index=True,
                    quotechar="'",
                    sep=";",
                    decimal=",",
                )
                df_2.to_csv(
                    csv_filename3,
                    index_label=variables_export_name_csv_file[0],
                    mode="a",
                    index=True,
                    quotechar="'",
                    sep=";",
                    decimal=",",
                )
        print(
            "\r",
            "Step 5/5: Store adjusted measurement points... ",
            int((i / (2 * N_TOR_POINT_PAIRS)) * 100),
            "%",
            end="",
        )

    print("\r", "Step 5/5: Store adjusted measurement points...  100 %")

    # plt.close(fig1)
    # plt.close(fig2)
    # plt.close(fig3)
    # plt.close(fig4)
    # plt.close(fig5)
    if BLADE_PITCH_CORR_FLAG:
        shutil.rmtree(pitch_corrected_dir)
    else:
        pass
    plt.show()