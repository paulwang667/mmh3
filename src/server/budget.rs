//! A fixed ceiling on one parallel worker, in addition to any global budget.
pub(super) fn parse(text: &str, cards: &[Option<usize>]) -> Result<(usize, usize), &'static str> {
    const FORMAT: &str = "expected --device-vram-budget CARD=GiB (positive whole GiB)";
    let (card, gib) = text.split_once('=').ok_or(FORMAT)?;
    let device: usize = card.parse().map_err(|_| FORMAT)?;
    if !cards.contains(&Some(device)) {
        return Err("--device-vram-budget must name a card in --parallel-devices");
    }
    let gib: usize = gib.parse().map_err(|_| FORMAT)?;
    let bytes = gib.checked_mul(1 << 30).filter(|&b| b > 0).ok_or(FORMAT)?;
    Ok((device, bytes))
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_a_parallel_card_can_be_capped() {
        let cards = [Some(0), Some(1)];
        assert_eq!(super::parse("1=33", &cards), Ok((1, 33usize << 30)));
        for s in ["1", "1=0", "1=-1", "1=NaN", "2=34", "1=33=31", "0=18446744073709551615"] {
            assert!(super::parse(s, &cards).is_err());
        }
        assert!(super::parse("0=33", &[None]).is_err());
    }
}
