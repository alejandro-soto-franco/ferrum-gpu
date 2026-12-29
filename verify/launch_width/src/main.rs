use ferrum_gpu_core::{Dim3, checked_allocation_bytes};
use tarskian::{Error, Op, Program};

fn main() {
    assert_eq!(usize::BITS, 64, "this receipt is a 64-bit-host witness");
    let p = Program::checked(vec![Op::A, Op::B, Op::Mul]).unwrap();
    let edges = [0, 1, 2, 65535, 65536, 1 << 31, u32::MAX - 1, u32::MAX];
    let mut dims = 0;
    let mut overflow = 0;
    let mut valid_bytes = 0;
    let mut rejected_bytes = 0;
    let mut check_dim = |x: u32, y: u32, z: u32| {
        let d = Dim3::new(x, y, z);
        let reference = u128::from(x) * u128::from(y) * u128::from(z);
        assert_eq!(d.product(), reference);
        let left = p.eval(u64::from(x), u64::from(y)).unwrap();
        match p.eval(left, u64::from(z)) {
            Ok(v) => assert_eq!(d.checked_product_u64(), Some(v)),
            Err(Error::Overflow) => {
                assert_eq!(d.checked_product_u64(), None);
                overflow += 1;
            }
            Err(e) => panic!("unexpected status {e:?}"),
        }
        dims += 1;
    };
    for x in edges {
        for y in edges {
            for z in edges {
                check_dim(x, y, z);
            }
        }
    }
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut check_bytes = |n: u64, width: u64| {
        let product = u128::from(n) * u128::from(width);
        let reference = (product <= isize::MAX as u128).then_some(product as usize);
        let admitted = checked_allocation_bytes(n as usize, width as usize);
        assert_eq!(admitted, reference);
        match p.eval(n, width) {
            Ok(v) if v <= isize::MAX as u64 => {
                assert_eq!(admitted, Some(v as usize));
                valid_bytes += 1;
            }
            Ok(_) | Err(Error::Overflow) => {
                assert_eq!(admitted, None);
                rejected_bytes += 1;
            }
            Err(e) => panic!("unexpected status {e:?}"),
        }
    };
    let extents = [
        0,
        1,
        2,
        4,
        8,
        256,
        1 << 32,
        isize::MAX as u64,
        1 << 63,
        u64::MAX,
    ];
    for n in extents {
        for width in extents {
            check_bytes(n, width);
        }
    }
    for _ in 0..1024 {
        check_dim(next() as u32, next() as u32, next() as u32);
        check_bytes(next(), next());
    }
    println!(
        "{{\"dimension_cases\":{dims},\"dimension_u64_overflow\":{overflow},\"allocation_admitted\":{valid_bytes},\"allocation_rejected\":{rejected_bytes},\"tarskian\":\"0.1.0-alpha.1\",\"scope\":\"finite CPU checked unsigned width witness; no device-kernel execution proof\"}}"
    );
}
