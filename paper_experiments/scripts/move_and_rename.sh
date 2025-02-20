#!/bin/bash

# Check if the correct number of arguments is provided
if [ $# -ne 2 ]; then
  echo "Usage: $0 <source_directory> <destination_directory>"
  exit 1
fi

# Assigning source and destination directories from arguments
source_dir=$1
destination_dir=$2

# Extract the base name of the directory (without path)
dir_name=$(basename "$source_dir")

# Move the directory to the destination
mv "$source_dir" "$destination_dir"

# Verify if the move was successful
if [ $? -ne 0 ]; then
  echo "Error: Failed to move directory."
  exit 1
fi

# Build the new path of the directory after moving
new_dir_path="${destination_dir}/${dir_name}"

# Check if the domain.pddl file exists inside the moved directory
domain_file="${new_dir_path}/domain.pddl"
if [ ! -f "$domain_file" ]; then
  echo "Error: domain.pddl file not found in $new_dir_path"
  exit 1
fi

# Rename domain.pddl to match the directory name
mv "$domain_file" "${new_dir_path}/${dir_name}.pddl"

rm "${new_dir_path}/api.py"
rm "${new_dir_path}/__init__.py"


# Verify if the renaming was successful
if [ $? -eq 0 ]; then
  echo "Successfully moved and renamed domain.pddl to ${dir_name}.pddl"
else
  echo "Error: Failed to rename domain.pddl"
fi

