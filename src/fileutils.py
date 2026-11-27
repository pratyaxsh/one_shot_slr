import os


def map_dir(source_dir, destination_dir, process_file):
    """Walk `source_dir` and write one .npy file per input file into `destination_dir`.

    The folder layout is copied (for example `<root>/<class_id>/<file>`).
    `process_file(source_path, destination_path)` does the work for one file.
    Files that already exist in the destination are skipped, so a run can be resumed.
    """
    for root, dirs, files in os.walk(source_dir):
        for dir_name in dirs:
            relative_path = os.path.relpath(os.path.join(root, dir_name), source_dir)
            os.makedirs(os.path.join(destination_dir, relative_path), exist_ok=True)

        for file_name in files:
            source_path = os.path.join(root, file_name)
            relative_path = os.path.relpath(source_path, source_dir)
            destination_path = os.path.join(destination_dir, relative_path)
            destination_path = os.path.splitext(destination_path)[0] + ".npy"
            if not os.path.exists(destination_path):
                print("Processing : ", source_path)
                process_file(source_path, destination_path)
