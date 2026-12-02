// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cell::RefCell, io, rc::Rc};

use super::*;
use crate::hugepage::{HugepageInfo, HugepagePool, PerNodeHugepages};

const PAGE: usize = 2 * 1024 * 1024;
const SIZE: usize = PAGE + 1;
const NODE: NumaNode = NumaNode(2);
const EXPLICIT: HugepageTier = HugepageTier::Explicit { page_size: PAGE };

#[derive(Debug, PartialEq, Eq)]
enum Op {
    Map(HugepageTier, usize),
    Bind(HugepageTier, NumaNode),
    Populate { len: usize, populated: usize },
    Touch(HugepageTier),
    Unmap(HugepageTier),
}

type Trace = Rc<RefCell<Vec<Op>>>;

struct Mapping {
    len: usize,
    tier: HugepageTier,
    trace: Trace,
}

impl Drop for Mapping {
    fn drop(&mut self) {
        self.trace.borrow_mut().push(Op::Unmap(self.tier));
    }
}

struct Fixture {
    snapshot: HugepageInfo,
    populate_failure: Option<(usize, i32)>,
    thp_map_fails: bool,
    trace: Trace,
}

impl Fixture {
    fn new(local_free: u64) -> Self {
        let pool = HugepagePool {
            page_size_bytes: PAGE,
            nr_pages: 100,
            free_pages: 50,
            resv_pages: 0,
            surplus_pages: 0,
        };
        Self {
            snapshot: HugepageInfo {
                pools: vec![pool],
                per_node: vec![PerNodeHugepages {
                    node: NODE,
                    pools: vec![HugepagePool {
                        free_pages: local_free,
                        ..pool
                    }],
                }],
                ..HugepageInfo::default()
            },
            populate_failure: None,
            thp_map_fails: false,
            trace: Trace::default(),
        }
    }

    fn allocate(&mut self, mode: HugepageMode) -> Result<HugepageTier> {
        self.allocate_size(SIZE, mode)
    }

    fn allocate_size(&mut self, size: usize, mode: HugepageMode) -> Result<HugepageTier> {
        let opt = MmappedPinnedOptions {
            size,
            numa_node: Some(NODE),
            hugepage_mode: mode,
            hugepage_size: Some(PAGE),
            ctx_device_id: 0,
        };
        MmappedPinnedStorage::allocate_with(&opt, self, |_, tier, policy| {
            assert_eq!(policy, NumaPlacementPolicy::Bound(NODE));
            Ok(tier)
        })
    }
}

impl SlabOs for Fixture {
    type Mapping = Mapping;

    fn map(&mut self, len: usize, tier: HugepageTier) -> Result<Mapping> {
        self.trace.borrow_mut().push(Op::Map(tier, len));
        if tier == HugepageTier::Thp && self.thp_map_fails {
            return Err(StorageError::AllocationFailed("THP mmap failed".into()));
        }
        Ok(Mapping {
            len,
            tier,
            trace: self.trace.clone(),
        })
    }

    fn bind(&mut self, mapping: &Mapping, node: NumaNode) -> std::result::Result<(), String> {
        self.trace.borrow_mut().push(Op::Bind(mapping.tier, node));
        Ok(())
    }

    fn hugepage_info(&mut self) -> HugepageInfo {
        self.snapshot.clone()
    }

    fn populate(&mut self, mapping: &Mapping) -> io::Result<()> {
        let (populated, result) = match self.populate_failure {
            Some((bytes, errno)) => (bytes, Err(io::Error::from_raw_os_error(errno))),
            None => (mapping.len, Ok(())),
        };
        self.trace.borrow_mut().push(Op::Populate {
            len: mapping.len,
            populated,
        });
        result
    }

    fn touch(&mut self, mapping: &Mapping) {
        self.trace.borrow_mut().push(Op::Touch(mapping.tier));
    }
}

fn anon_trace(tier: HugepageTier) -> [Op; 4] {
    [
        Op::Map(tier, round_up(SIZE, system_page_size())),
        Op::Bind(tier, NODE),
        Op::Touch(tier),
        Op::Unmap(tier),
    ]
}

#[test]
fn short_node_pool_falls_back_before_mapping() {
    let mut fixture = Fixture::new(1);
    assert!(fixture.snapshot.capacity_bytes_on_node(NODE, PAGE) > (2 * PAGE) as u64);
    assert!(fixture.snapshot.pools[0].free_bytes() > (2 * PAGE) as u64);
    let tier = fixture.allocate(HugepageMode::BestEffort).unwrap();
    assert_eq!(tier, HugepageTier::Thp, "{:?}", fixture.trace.borrow());
    assert_eq!(*fixture.trace.borrow(), anon_trace(HugepageTier::Thp));
}

#[test]
fn short_node_pool_required_reports_free_and_rounded_bytes() {
    let mut fixture = Fixture::new(1);
    let err = fixture
        .allocate(HugepageMode::Required)
        .unwrap_err()
        .to_string();
    assert!(err.contains("node 2"), "{err}");
    assert!(err.contains("2097152 free bytes"), "{err}");
    assert!(err.contains("4194304"), "{err}");
    assert!(fixture.trace.borrow().is_empty());
}

#[test]
fn missing_node_pool_skips_explicit_pages() {
    let mut fixture = Fixture::new(50);
    fixture.snapshot.per_node.clear();
    let err = fixture
        .allocate(HugepageMode::Required)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("no hugepage pool") && err.contains("node 2"),
        "{err}"
    );
    assert!(fixture.trace.borrow().is_empty());
}

#[test]
fn failed_population_discards_mapping_before_fallback() {
    let mut fixture = Fixture::new(2);
    fixture.populate_failure = Some((PAGE, libc::EFAULT));
    let tier = fixture.allocate(HugepageMode::BestEffort).unwrap();
    assert_eq!(tier, HugepageTier::Thp, "{:?}", fixture.trace.borrow());
    let mut expected = vec![
        Op::Map(EXPLICIT, 2 * PAGE),
        Op::Bind(EXPLICIT, NODE),
        Op::Populate {
            len: 2 * PAGE,
            populated: PAGE,
        },
        Op::Unmap(EXPLICIT),
    ];
    expected.extend(anon_trace(HugepageTier::Thp));
    assert_eq!(*fixture.trace.borrow(), expected);
}

#[test]
fn unsupported_population_fails_required_without_a_touch() {
    let mut fixture = Fixture::new(2);
    fixture.populate_failure = Some((0, libc::EINVAL));
    let err = fixture
        .allocate(HugepageMode::Required)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("MADV_POPULATE_WRITE") && err.contains("node 2"),
        "{err}"
    );
    assert_eq!(
        *fixture.trace.borrow(),
        [
            Op::Map(EXPLICIT, 2 * PAGE),
            Op::Bind(EXPLICIT, NODE),
            Op::Populate {
                len: 2 * PAGE,
                populated: 0
            },
            Op::Unmap(EXPLICIT),
        ]
    );
}

#[test]
fn sufficient_node_pool_keeps_explicit_tier() {
    let mut fixture = Fixture::new(2);
    assert_eq!(fixture.allocate(HugepageMode::Required).unwrap(), EXPLICIT);
    assert_eq!(
        *fixture.trace.borrow(),
        [
            Op::Map(EXPLICIT, 2 * PAGE),
            Op::Bind(EXPLICIT, NODE),
            Op::Populate {
                len: 2 * PAGE,
                populated: 2 * PAGE
            },
            Op::Unmap(EXPLICIT),
        ]
    );
}

#[test]
fn disabled_uses_anon_even_with_a_full_pool() {
    let mut fixture = Fixture::new(50);
    assert_eq!(
        fixture.allocate(HugepageMode::Disabled).unwrap(),
        HugepageTier::None
    );
    assert_eq!(*fixture.trace.borrow(), anon_trace(HugepageTier::None));
}

#[test]
fn best_effort_reports_plain_anon_when_thp_map_fails() {
    let mut fixture = Fixture::new(1);
    fixture.thp_map_fails = true;
    assert_eq!(
        fixture.allocate(HugepageMode::BestEffort).unwrap(),
        HugepageTier::None
    );
    let mut expected = vec![Op::Map(
        HugepageTier::Thp,
        round_up(SIZE, system_page_size()),
    )];
    expected.extend(anon_trace(HugepageTier::None));
    assert_eq!(*fixture.trace.borrow(), expected);
}

#[test]
fn required_rejects_rounded_length_overflow_before_mapping() {
    let mut fixture = Fixture::new(50);
    let err = fixture
        .allocate_size(usize::MAX, HugepageMode::Required)
        .unwrap_err()
        .to_string();
    assert!(err.contains("rounded hugetlb length overflows"), "{err}");
    assert!(fixture.trace.borrow().is_empty());
}
