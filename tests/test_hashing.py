from PIL import Image

from skin_lesion.hashing import BKTree, difference_hash, hamming_distance


def test_difference_hash_is_stable_for_identical_pixels() -> None:
    image = Image.new("RGB", (32, 32), "red")

    assert difference_hash(image) == difference_hash(image.copy())


def test_bk_tree_finds_close_hashes() -> None:
    tree = BKTree()
    tree.add(0b0000)
    tree.add(0b1111)

    assert tree.query(0b0001, radius=1) == [0b0000]
    assert hamming_distance(0b1010, 0b0011) == 2
