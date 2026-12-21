//! Contiguous closed-loop component index partition over a flat array of `n` vertices/edges.

/// Contiguous closed-loop component index partition over a flat array of `n` vertices/edges.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CurveComponents {
    /// Cumulative start offsets `[0, n0, n0 + n1, ...]`; empty or `[0]` represents one loop.
    pub offsets: Vec<usize>,
}

impl CurveComponents {
    pub fn single(n: usize) -> Self {
        Self {
            offsets: vec![0, n],
        }
    }

    pub fn from_lengths(lengths: &[usize]) -> Self {
        let mut offsets = Vec::with_capacity(lengths.len() + 1);
        offsets.push(0);
        let mut acc = 0usize;
        for &len in lengths {
            acc += len;
            offsets.push(acc);
        }
        Self { offsets }
    }

    pub fn resolve(n: usize, n0: usize, opt: Option<&Self>) -> Self {
        if let Some(c) = opt {
            if c.offsets.len() >= 2 && *c.offsets.last().unwrap() == n {
                return c.clone();
            }
        }
        if n0 > 0 && n0 < n {
            Self {
                offsets: vec![0, n0, n],
            }
        } else {
            Self::single(n)
        }
    }

    #[inline]
    pub fn count(&self) -> usize {
        if self.offsets.len() >= 2 {
            self.offsets.len() - 1
        } else {
            1
        }
    }

    #[inline]
    pub fn range(&self, cid: usize, n: usize) -> (usize, usize) {
        if self.offsets.len() >= 2 && cid + 1 < self.offsets.len() {
            (self.offsets[cid].min(n), self.offsets[cid + 1].min(n))
        } else {
            (0, n)
        }
    }

    pub fn build_next_prev(&self, n: usize) -> (Vec<usize>, Vec<usize>) {
        let mut nxt = vec![0usize; n];
        let mut prv = vec![0usize; n];
        for cid in 0..self.count() {
            let (c0, c1) = self.range(cid, n);
            if c1 <= c0 {
                continue;
            }
            let len = c1 - c0;
            for k in 0..len {
                let idx = c0 + k;
                nxt[idx] = c0 + (k + 1) % len;
                prv[idx] = c0 + (k + len - 1) % len;
            }
        }
        (nxt, prv)
    }

    #[inline]
    pub fn comp_of(&self, i: usize, n: usize) -> usize {
        if self.offsets.len() < 2 {
            return 0;
        }
        for cid in 0..(self.offsets.len() - 1) {
            let (c0, c1) = self.range(cid, n);
            if i >= c0 && i < c1 {
                return cid;
            }
        }
        self.count().saturating_sub(1)
    }

    #[inline]
    pub fn same_comp_skip(&self, i: usize, j: usize, n: usize, skip: usize) -> bool {
        if i == j {
            return true;
        }
        if skip == 0 {
            return false;
        }
        let ci = self.comp_of(i, n);
        let cj = self.comp_of(j, n);
        if ci != cj {
            return false;
        }
        let (c0, c1) = self.range(ci, n);
        let len = c1 - c0;
        if len == 0 {
            return true;
        }
        let li = i - c0;
        let lj = j - c0;
        let d = li.abs_diff(lj);
        d.min(len - d) <= skip
    }
}
