// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(target_os = "linux", feature = "testing-cuda"))]

//! Keep this test in its own executable so its first CUDA call starts cold.

use cudarc::driver::{result::device, sys};
use kvbm_memory::numa::{
    NumaNode, PciAddress, get_device_numa_node, get_pci_bus_address_from_cuda,
};
use std::{ffi::CStr, fs};

#[test]
fn cold_pci_lookup() {
    let pci = get_pci_bus_address_from_cuda(0).expect("PCI address for CUDA device 0");

    let dev = device::get(0).unwrap();
    let mut expected_pci = [0u8; 32];
    let mut flags = 0;
    let mut active = 0;
    // SAFETY: `dev` is a CUDA device and the output pointers are writable.
    unsafe {
        sys::cuDeviceGetPCIBusId(
            expected_pci.as_mut_ptr().cast(),
            expected_pci.len() as i32,
            dev,
        )
        .result()
        .unwrap();
        sys::cuDevicePrimaryCtxGetState(dev, &mut flags, &mut active)
            .result()
            .unwrap();
    }
    let expected_pci = CStr::from_bytes_until_nul(&expected_pci)
        .unwrap()
        .to_str()
        .unwrap();
    assert_eq!(pci, PciAddress::parse(expected_pci).unwrap().to_string());
    assert_eq!(
        active, 0,
        "PCI lookup must leave the primary context inactive"
    );
    println!("CUDA device 0 PCI address: {pci}");

    let missing_ordinal = u32::try_from(device::get_count().unwrap()).unwrap();
    assert_eq!(get_pci_bus_address_from_cuda(missing_ordinal), None);

    if let Ok(node) = fs::read_to_string(format!("/sys/bus/pci/devices/{pci}/numa_node")) {
        let node: i32 = node.trim().parse().unwrap();
        if let Ok(node) = u32::try_from(node) {
            assert_eq!(get_device_numa_node(0), Some(NumaNode(node)));
            println!("CUDA device 0 sysfs NUMA node: {node}");
        }
    }
}
