#!/usr/bin/env bash
# Run from this directory: sudo bash ./wsl_align_user_ids.sh
set -euo pipefail
trap 'echo "[Log] Error: configuration failed at line ${LINENO}." >&2' ERR
trap 'exit_code=$?
if [[ "${exit_code}" -eq 0 ]]; then
    echo "[Success] WSL user configuration completed."
else
    echo "[Fail] WSL user configuration stopped (exit code: ${exit_code})." >&2
fi' EXIT

# Match the user IDs in the existing Docker image.
USERNAME="toru"
UID_NUM=1000
OLD_GID=1000
GID_NUM=1001
HOME_DIR="/home/${USERNAME}"

if [[ "${EUID}" -ne 0 ]]; then
    echo "[Log] Error: run with sudo bash ./wsl_align_user_ids.sh" >&2
    exit 1
fi

# Validate the expected WSL setup before changing anything.
echo "[Log] Checking the existing user, groups, and home directory."
if [[ "$(id -u "${USERNAME}")" != "${UID_NUM}" ]]; then
    echo "[Log] Error: '${USERNAME}' must already exist with UID ${UID_NUM}." >&2
    exit 1
fi
current_gid=$(id -g "${USERNAME}")
if [[ "${current_gid}" != "${OLD_GID}" && "${current_gid}" != "${GID_NUM}" ]]; then
    echo "[Log] Error: unexpected primary GID ${current_gid}." >&2
    exit 1
fi
group_entry=$(getent group "${USERNAME}")
IFS=: read -r _ _ group_gid _ <<< "${group_entry}"
if [[ "${group_gid}" != "${current_gid}" ]]; then
    echo "[Log] Error: '${USERNAME}' must use its own named group as its primary group." >&2
    exit 1
fi
if target_group=$(getent group "${GID_NUM}"); then
    if [[ "${target_group%%:*}" != "${USERNAME}" ]]; then
        echo "[Log] Error: GID ${GID_NUM} is already used by another group." >&2
        exit 1
    fi
fi
getent group docker >/dev/null
user_home=$(getent passwd "${USERNAME}" | cut -d: -f6)
if [[ "${user_home}" != "${HOME_DIR}" || ! -d "${HOME_DIR}" || -L "${HOME_DIR}" ]]; then
    echo "[Log] Error: expected a regular home directory at ${HOME_DIR}." >&2
    exit 1
fi

if [[ "${group_gid}" != "${GID_NUM}" ]]; then
    echo "[Log] Changing '${USERNAME}' group GID: ${group_gid} -> ${GID_NUM}."
    groupmod -g "${GID_NUM}" "${USERNAME}"
else
    echo "[Log] '${USERNAME}' group already has GID ${GID_NUM}."
fi
echo "[Log] Setting the primary group and adding '${USERNAME}' to the docker group."
usermod -g "${GID_NUM}" -aG docker "${USERNAME}"

# Keep this step repeatable even if a previous run stopped after groupmod.
# Do not follow symlinks or traverse other filesystems.
echo "[Log] Updating group ownership from ${OLD_GID} to ${GID_NUM} within ${HOME_DIR}."
find "${HOME_DIR}" -xdev -gid "${OLD_GID}" \
    -exec chgrp -h "${GID_NUM}" -- {} +

user_info=$(id "${USERNAME}")
echo "[Log] ${user_info}"
echo "[Log] Restart Ubuntu from PowerShell to refresh your login groups:"
echo "[Log]   wsl --terminate Ubuntu"
echo "[Log]   wsl -d Ubuntu"
echo "[Log] Then verify with: id; docker ps"
