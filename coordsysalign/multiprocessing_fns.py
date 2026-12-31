import os
from multiprocessing import (
    Condition,
    Lock,
    Queue,
    Value,
    shared_memory,
)

import numpy as np
from vicpyx import (
    RigidTransformation,
    Rotation,
    VicDataSet,
)

from coordsysalign.transformation_fns import find_rotation, find_translation, calculate_circle_rotation_matrix
from geomfitty import fit3d, geom3d


def put_to_queue(input_out_file_folder, file_path_queue: Queue, number_of_workers):
    file_counter = 0
    for file_path in input_out_file_folder:
        file_path_queue.put((file_counter, file_path))
        file_counter = file_counter + 1

    for _ in range(number_of_workers):
        file_path_queue.put(None)


def read_file(file_name, subset_index, check_aoi_is_empty=False):
    dataset = VicDataSet()
    if dataset.load(file_name) == False:
        print("Could not load data set\n")
        exit(-1)

    size = 0
    for aoi in range(dataset.num_data()):
        d = dataset.data(aoi)
        size += d.matrix_size()

    found_array = np.empty((size), int)
    coordinates = np.empty((size, 3), float)
    xyz_sigmas = np.empty((size, 3), float)
    aoi_number = np.empty((size), int)
    index_in_aoi = np.empty((size), int)

    index = 0
    for aoi in range(dataset.num_data()):
        d = dataset.data(aoi)
        rows = d.get_values(
            ["sigma", "X", "Y", "Z", "U", "V", "W", "SIGMA_X", "SIGMA_Y", "SIGMA_Z"]
        )
        rows = rows.view(np.float32).reshape(rows.shape[0], -1)
        rows = rows.T
        found_array_for_aoi = np.where(rows[0] < 0, 0, 1)
        coordinates_for_aoi = (rows[1:4] + rows[4:7]).T
        xyz_sigma_for_aoi = rows[7:10].T

        if check_aoi_is_empty:
            assert len(np.where(found_array_for_aoi == 1)[0]) > 0, (
                f"No visible points were found in AoI {aoi}."
            )

        found_array[index: index + len(found_array_for_aoi)] = found_array_for_aoi
        coordinates[index: index + len(coordinates_for_aoi)] = coordinates_for_aoi
        xyz_sigmas[index: index + len(xyz_sigma_for_aoi)] = xyz_sigma_for_aoi
        aoi_number[index: index + len(xyz_sigma_for_aoi)] = np.full((len(xyz_sigma_for_aoi)), aoi)
        index_in_aoi[index: index + len(xyz_sigma_for_aoi)] = np.arange(len(found_array_for_aoi))
        index += len(found_array_for_aoi)

    if subset_index is not None:
        found_array = found_array[subset_index]
        coordinates = coordinates[subset_index]
        xyz_sigmas = xyz_sigmas[subset_index]
        aoi_number = aoi_number[subset_index]
        index_in_aoi = index_in_aoi[subset_index]

    return found_array, coordinates, xyz_sigmas, aoi_number, index_in_aoi


def read_file_mean_aoi_pos_2d(file_name):
    data = VicDataSet()
    if data.load(file_name) == False:
        print("Could not load data set\n\n")
        exit(-1)

    coordinates = np.empty((data.num_data(), 2), float)
    for aoi in range(data.num_data()):
        d = data.data(aoi)
        rows = d.get_values(["sigma", "x", "y", "u", "v"])
        rows = rows.view(np.float32).reshape(rows.shape[0], -1)
        rows = rows.T
        found_array_for_aoi = np.where(rows[0] < 0, 0, 1)
        indices_found_temp = np.where(found_array_for_aoi == 1)[0]
        coordinates_for_aoi = (rows[1:3] + rows[3:5]).T
        coordinates[aoi] = np.mean(coordinates_for_aoi[indices_found_temp], axis=0)
    return coordinates


def read_file_pos_2d_at_index(file_name, interesting_subsets_id_vicpy):
    var_ids = []
    data = VicDataSet()
    if data.load(file_name) == False:
        print("Could not load data set\n\n")
        exit(-1)
    coordinates = np.empty((0, 2), int)
    for aoi in range(data.num_data()):
        d = data.data(aoi)
        if len(var_ids) == 0:
            for var in ["x", "y", "u", "v"]:
                idx = d.variable_index(var)
                if idx < 0:
                    print("Could not find variable %s" % var)
                else:
                    var_ids.append(idx)
        values = np.array(d.values(interesting_subsets_id_vicpy[aoi], var_ids))
        values = np.array([values[0:2] + values[2:4]])
        values = np.round(values)
        coordinates = np.append(coordinates, values, axis=0)

    return coordinates


class SharedMemory:
    def __init__(self, content):
        self.shm_list = []
        self.shape_list = []
        self.dtype_list = []
        self.lock1 = Lock()
        self.shm_ready_to_read = Condition(self.lock1)
        self.global_file_number = Value("i", 0)
        self.lock2 = Lock()
        self.condition = Condition(self.lock2)
        for item in content:
            item_size = int(np.prod(item.shape) * np.dtype(item.dtype).itemsize)
            self.shm_list.append(shared_memory.SharedMemory(create=True, size=item_size))
            self.shape_list.append(item.shape)
            self.dtype_list.append(item.dtype)
        self.shm_ready_to_read.acquire()

    def put(self, file_number, content):
        with self.condition:
            while True:
                if self.global_file_number.value < file_number:
                    self.condition.wait()
                else:
                    break
        for i, item in enumerate(content):
            shm_buf = np.ndarray(
                self.shape_list[i],
                dtype=self.dtype_list[i],
                buffer=self.shm_list[i].buf,
            )
            np.copyto(shm_buf, item)
        self.shm_ready_to_read.release()

    def get(self):
        self.shm_ready_to_read.acquire()
        return_list = []
        for i in range(len(self.shm_list)):
            shm_buf = np.ndarray(
                self.shape_list[i],
                dtype=self.dtype_list[i],
                buffer=self.shm_list[i].buf,
            )
            return_list.append(shm_buf[:].copy())
        with self.global_file_number.get_lock():
            self.global_file_number.value += 1
        with self.condition:
            self.condition.notify_all()

        return return_list


def read_file_point_loop(file_name_queue, shared_memory: SharedMemory, subset_index):
    data = VicDataSet()
    var_names = ["sigma", "X", "Y", "Z", "U", "V", "W"]
    var_ids = []
    while True:
        content = file_name_queue.get()
        if content is None:
            break

        file_number, file_name = content
        if data.load(file_name) == False:
            print("Could not load data set\n\n")
            exit(-1)

        startindex_roi = 0
        coordinate = None
        for aoi in range(data.num_data()):
            d = data.data(aoi)
            current_size = d.matrix_size()
            if subset_index < startindex_roi or subset_index > startindex_roi + current_size:
                startindex_roi += current_size
                continue
            local_index = subset_index - startindex_roi
            startindex_roi += current_size

            if len(var_ids) == 0:
                for var in var_names:
                    idx = d.variable_index(var)
                    if idx < 0:
                        print("Could not find variable %s" % var)
                    else:
                        var_ids.append(idx)

            values = np.array(d.values(local_index, var_ids))
            coordinate = values[1:4] + values[4:7]

        assert coordinate is not None, "Index Error"
        shared_memory.put(file_number, [values[0] > 0, coordinate])


def read_file_loop(file_name_queue, shared_memory: SharedMemory, subset_index):
    data = VicDataSet()
    while True:
        content = file_name_queue.get()
        if content is None:
            break

        file_number, file_name = content
        if data.load(file_name) == False:
            print("Could not load data set\n\n")
            exit(-1)

        size = 0
        for aoi in range(data.num_data()):
            d = data.data(aoi)
            size += d.matrix_size()

        found_array = np.empty((size), int)
        coordinates = np.empty((size, 3), float)
        xyz_sigmas = np.empty((size, 3), float)
        aoi_number = np.empty((size), int)

        index = 0
        for aoi in range(data.num_data()):
            d = data.data(aoi)
            rows = d.get_values(
                ["sigma", "X", "Y", "Z", "U", "V", "W", "SIGMA_X", "SIGMA_Y", "SIGMA_Z"]
            )
            rows = rows.view(np.float32).reshape(rows.shape[0], -1)
            rows = rows.T
            found_array_for_aoi = np.where(rows[0] < 0, 0, 1)
            coordinates_for_aoi = (rows[1:4] + rows[4:7]).T
            xyz_sigma_for_aoi = rows[7:10].T

            found_array[index: index + len(found_array_for_aoi)] = found_array_for_aoi
            coordinates[index: index + len(coordinates_for_aoi)] = coordinates_for_aoi
            xyz_sigmas[index: index + len(xyz_sigma_for_aoi)] = xyz_sigma_for_aoi
            aoi_number[index: index + len(xyz_sigma_for_aoi)] = np.full((len(xyz_sigma_for_aoi)), aoi)
            index += len(found_array_for_aoi)

        if subset_index is not None:
            found_array = found_array[subset_index]
            coordinates = coordinates[subset_index]
            xyz_sigmas = xyz_sigmas[subset_index]
            aoi_number = aoi_number[subset_index]

        shared_memory.put(file_number, [found_array, coordinates, xyz_sigmas, aoi_number])


def process_out_files_mult_point_tor(
    file_path_queue,
    output_path1,
    output_path2,
    translation_vector_arg,
    rotation_matrix_ave,
    rotation_matrix_arg,
    roi_ids_near_center,
    found_array_first_frame,
    coordinates_first_frame,
    shared_mem: SharedMemory,
    interesting_subsets_id_vicpy,
    variables_export_name_out_file,
    BLADE_PITCH_CORR_FLAG,
    wo_pitch_out_file_list,
    N_TOR_POINT_PAIRS,
    SAVE_OUTPUT_FLAG,
    translation_vector_list=None,
):
    var_ids = []
    data = VicDataSet()
    oop_ip_data = VicDataSet()
    oop_ip_translation_vector = (
        float(translation_vector_arg[0]),
        float(translation_vector_arg[1]),
        float(translation_vector_arg[2]),
    )

    while True:
        translation = RigidTransformation()
        rotation_obj = Rotation()
        rotation = RigidTransformation()

        oop_ip_translation = RigidTransformation()
        oop_ip_rotation_obj = Rotation()
        oop_ip_rotation = RigidTransformation()

        content = file_path_queue.get()
        if content is None:
            break
        file_number, file = content
        _, tail = os.path.split(file)

        # Use per-band / per-transition translation for torsion (data) when supplied.
        if translation_vector_list is not None:
            t_vec = translation_vector_list[file_number]
            if np.ndim(t_vec) != 1 or len(t_vec) != 3 or np.isnan(t_vec).any():
                translation_vector = oop_ip_translation_vector
            else:
                translation_vector = (float(t_vec[0]), float(t_vec[1]), float(t_vec[2]))
        else:
            translation_vector = oop_ip_translation_vector

        rotation_matrix = rotation_matrix_arg[file_number].copy()
        if np.ndim(rotation_matrix) != 2 or np.isnan(rotation_matrix).any():
            rotation_matrix = rotation_matrix_ave.copy()
        oop_ip_rotation_matrix = rotation_matrix_ave.copy()

        translation.set_translation(translation_vector)
        rotation_obj.set_matrix(rotation_matrix)
        rotation.set_rotation(rotation_obj)

        oop_ip_translation.set_translation(oop_ip_translation_vector)
        oop_ip_rotation_obj.set_matrix(oop_ip_rotation_matrix)
        oop_ip_rotation.set_rotation(oop_ip_rotation_obj)

        if data.load(file) == False:
            print("Could not load data set\n\n")
            exit(-1)

        if BLADE_PITCH_CORR_FLAG:
            if oop_ip_data.load(wo_pitch_out_file_list[file_number]) == False:
                print("Could not load data set\n\n")
                exit(-1)
        else:
            oop_ip_data = data.copy()

        # Yaw-band / transition-frame translation & rotation for torsion CSVs (and koordNachGL).
        data.transform(translation, False)
        data.transform(rotation, False)

        # Fixed full-dataset translation & rotation for SchlagSchwenk CSVs (and koordNachGL_noRot).
        oop_ip_data.transform(oop_ip_translation, False)
        oop_ip_data.transform(oop_ip_rotation, False)

        if SAVE_OUTPUT_FLAG:
            data.save(output_path1 + tail)

        coordinates_for_ret = np.empty(
            (data.num_data(), 2 * N_TOR_POINT_PAIRS + 1, len(variables_export_name_out_file)), float
        )

        for aoi in range(data.num_data()):
            d = data.data(aoi)
            if len(var_ids) == 0:
                for var in variables_export_name_out_file:
                    idx = d.variable_index(var)
                    if idx < 0:
                        print("Could not find variable %s" % var)
                    else:
                        var_ids.append(idx)
            for i in range(1, 2 * N_TOR_POINT_PAIRS + 1):
                coordinates_for_ret[aoi, i] = np.array(d.values(interesting_subsets_id_vicpy[aoi, i], var_ids))

        found_array = np.empty((0), int)
        coordinates = np.empty((0, 3), float)
        for aoi in roi_ids_near_center:
            d = oop_ip_data.data(aoi)
            rows = d.get_values(["sigma", "X", "Y", "Z", "U", "V", "W"])
            rows = rows.view(np.float32).reshape(rows.shape[0], -1)
            rows = rows.T
            found_array_for_aoi = np.where(rows[0] < 0, 0, 1)
            coordinates_for_aoi = (rows[1:4] + rows[4:7]).T
            found_array = np.append(found_array, found_array_for_aoi, axis=0)
            coordinates = np.append(coordinates, coordinates_for_aoi, axis=0)

        sum_found_array = found_array_first_frame + found_array
        indices_in_both_frames = np.where(sum_found_array == 2)[0]

        assert len(indices_in_both_frames) > 5, (
            f"Not enough points in the root AoI to conduct rigid body elimination. File: {file}"
        )

        coordinates_in_ref_frame = coordinates_first_frame[indices_in_both_frames]
        coordinates_in_current_frame = coordinates[indices_in_both_frames]

        found_rot_mat = find_rotation(coordinates_in_ref_frame, coordinates_in_current_frame)
        root_points_current_image_both = np.dot(found_rot_mat, coordinates_in_current_frame.T).T
        found_translation = find_translation(coordinates_in_ref_frame, root_points_current_image_both)

        translation = RigidTransformation()
        translation_vector = (found_translation[0], found_translation[1], found_translation[2])
        translation.set_translation(translation_vector)

        rotation_obj = Rotation()
        rotation_obj.set_matrix(found_rot_mat)

        rotation = RigidTransformation()
        rotation.set_rotation(rotation_obj)

        if file_number > 0:
            oop_ip_data.transform(rotation, True)
            oop_ip_data.transform(translation, True)

        if SAVE_OUTPUT_FLAG:
            oop_ip_data.save(output_path2 + tail)

        for aoi in range(oop_ip_data.num_data()):
            d = oop_ip_data.data(aoi)
            if len(var_ids) == 0:
                for var in variables_export_name_out_file:
                    idx = d.variable_index(var)
                    if idx < 0:
                        print("Could not find variable %s" % var)
                    else:
                        var_ids.append(idx)
            coordinates_for_ret[aoi, 0] = np.array(d.values(interesting_subsets_id_vicpy[aoi, 0], var_ids))

        shared_mem.put(file_number, [coordinates_for_ret])


def calculate_indiv_yaw_rotmat(
    file_path_queue,
    shared_memory: SharedMemory,
    test_subsets_list,
    indices_of_inner_subsets,
    rot_x,
    mean_position_array,
    aoi_ids_near_center,
    out_file_list,
    banded_indices,
):
    dataset = VicDataSet()
    while True:
        content = file_path_queue.get()
        if content is None:
            break

        out_file_idx, out_file = content
        if out_file_idx in banded_indices:
            shared_memory.put(out_file_idx, [np.nan, np.full(3, np.nan)])
            continue

        if dataset.load(out_file) == False:
            print("Could not load data set\n")
            exit(-1)

        visibility_b, coordinates_b, _, _, _ = read_file(out_file, test_subsets_list)
        vis_idx = np.nonzero(visibility_b[indices_of_inner_subsets])[0]
        inner_pts = coordinates_b[indices_of_inner_subsets][vis_idx]

        better_rad = np.mean(
            np.linalg.norm(
                mean_position_array[aoi_ids_near_center] - np.mean(inner_pts, axis=0),
                axis=1,
            )
        )
        initial_guess = geom3d.Circle3D(np.mean(inner_pts, axis=0), [1, 0, 0], better_rad)
        better_circle = fit3d.circle3D_fit(inner_pts, initial_guess=initial_guess)

        try:
            better_circle_dir = better_circle.direction
            if better_circle_dir[-1] > 0:
                better_circle_dir = better_circle_dir * -1
            rotation_matrix_current = calculate_circle_rotation_matrix(better_circle_dir, 1)
            rotation_matrix_current = np.matmul(rot_x, rotation_matrix_current)
            circle_center_current = np.asarray(better_circle.center, dtype=float)
        except AttributeError:
            print(
                f"Failed to calculate rotation matrix. 'better_circle' is not a valid circle object: {better_circle}"
            )
            rotation_matrix_current = np.full((3, 3), np.nan)
            circle_center_current = np.full(3, np.nan)


        print(
            "\r",
            "Step 3.5/5: Calculate individual rotation matrices to correct yaw... {0} % ".format(
                int(out_file_idx / len(out_file_list) * 100)
            ),
            end="",
        )
        shared_memory.put(out_file_idx, [rotation_matrix_current, circle_center_current])