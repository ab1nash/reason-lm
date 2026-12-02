// Live point cuts: the cut rate is epsilon, every visible block is cut equally often, hidden blocks never, and the
// recorded probability is what the draws show.
use reason_lm::engine::live::{LiveCuts, cut_words, follow_margin};

const ROW_TYPES: usize = 5;

#[test]
fn cuts_hit_visible_blocks_uniformly_at_rate_epsilon() {
    let mut words = vec![0u32; 448];
    words[10] = 0b00010;
    words[300] = 0b11111;
    let visible_blocks = 6;
    let mut cuts = LiveCuts::new(0.2, 7);
    let draws = 60_000;
    let mut cut_counts = std::collections::BTreeMap::new();
    for expected_decision in 0..draws {
        let (decision, cut) = cuts.draw(&words, ROW_TYPES);
        assert_eq!(decision, expected_decision);
        if let Some((block, probability)) = cut {
            assert!((words[block / ROW_TYPES] >> (block % ROW_TYPES)) & 1 == 1, "cut a hidden block");
            assert!((probability - 0.2 / visible_blocks as f64).abs() < 1e-12);
            *cut_counts.entry(block).or_insert(0usize) += 1;
        }
    }
    let total_cuts: usize = cut_counts.values().sum();
    assert!((total_cuts as f64 / draws as f64 - 0.2).abs() < 0.01, "cut rate {}", total_cuts as f64 / draws as f64);
    assert_eq!(cut_counts.len(), visible_blocks);
    for (block, count) in &cut_counts {
        let share = *count as f64 / draws as f64;
        assert!((share - 0.2 / visible_blocks as f64).abs() < 0.005, "block {block} cut at {share}");
    }
}

#[test]
fn no_visible_block_means_no_cut() {
    let mut cuts = LiveCuts::new(1.0, 1);
    assert_eq!(cuts.draw(&[0u32; 448], ROW_TYPES).1, None);
}

#[test]
fn cut_words_clear_one_bit_and_margin_is_over_the_best_other() {
    let words = vec![0b10101u32; 4];
    let cut = cut_words(&words, 2 * ROW_TYPES + 2, ROW_TYPES);
    assert_eq!(cut, vec![0b10101, 0b10101, 0b10001, 0b10101]);
    assert_eq!(follow_margin(&[2.0, 0.5, 1.0], 0), 1.0);
    assert_eq!(follow_margin(&[2.0, 0.5, 1.0], 2), -1.0);
}
