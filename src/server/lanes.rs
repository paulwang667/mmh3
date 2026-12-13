//! FIFO shared by independent generators. Prefer the first card when both are idle.
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
struct Pending {
    ids: VecDeque<String>,
    busy: Vec<bool>,
}
impl Pending {
    fn new(n: usize) -> Self {
        Self {
            ids: VecDeque::new(),
            busy: vec![false; n],
        }
    }
    fn take(&mut self, lane: usize) -> Option<String> {
        if self.busy.iter().position(|b| !*b) != Some(lane) {
            return None;
        }
        let id = self.ids.pop_front()?;
        self.busy[lane] = true;
        Some(id)
    }
}

pub(crate) struct Queue {
    state: Mutex<Pending>,
    ready: Condvar,
}
impl Queue {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            state: Mutex::new(Pending::new(n)),
            ready: Condvar::new(),
        }
    }
    pub(crate) fn push(&self, id: String) {
        self.state.lock().expect("queue").ids.push_back(id);
        self.ready.notify_all();
    }
    pub(crate) fn next(&self, lane: usize) -> String {
        let mut q = self.state.lock().expect("queue");
        loop {
            if let Some(id) = q.take(lane) {
                self.ready.notify_all();
                return id;
            }
            q = self.ready.wait(q).expect("queue");
        }
    }
    pub(crate) fn release(&self, lane: usize) {
        self.state.lock().expect("queue").busy[lane] = false;
        self.ready.notify_all();
    }
}
pub(crate) fn devices(s: &str, count: usize) -> Result<Vec<usize>, String> {
    let mut cards = Vec::new();
    for item in s.split(',') {
        let i = item
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("invalid device {item}"))?;
        if i >= count || cards.contains(&i) {
            return Err(format!("invalid or repeated device {i}"));
        }
        cards.push(i);
    }
    if cards.len() < 2 {
        return Err("parallel generation needs two or more distinct CUDA devices".into());
    }
    Ok(cards)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn picks_first_free_and_preserves_order() {
        let mut q = Pending::new(2);
        q.ids.extend(["a", "b", "c"].map(str::to_owned));
        assert_eq!(q.take(1), None);
        assert_eq!(q.take(0).as_deref(), Some("a"));
        assert_eq!(q.take(1).as_deref(), Some("b"));
        assert_eq!(q.take(0), None);
        assert_eq!(q.take(1), None);
        q.busy[1] = false;
        assert_eq!(q.take(1).as_deref(), Some("c"));
    }
    #[test]
    fn multiple_ranks_on_one_card_are_not_independent_lanes() {
        assert_eq!(devices("0,1", 2).unwrap(), vec![0, 1]);
        for s in ["0", "0,0", "1,2", "1,", "no", ""] {
            assert!(devices(s, 2).is_err(), "{s}");
        }
    }
}
