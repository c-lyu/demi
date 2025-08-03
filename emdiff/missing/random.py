import numpy as np

from emdiff.missing._base import MissingPattern
from emdiff.missing._registry import register_missing


def _mcar(
    shape,
    p: float,
) -> np.ndarray:
    assert 0 < p < 1, f"p must be in range (0, 1), but got {p}"
    return (np.random.rand(*shape) >= p).astype("uint8")


@register_missing("random")
class RandomMissing(MissingPattern):
    @staticmethod
    def generate(
        shape,
        p: float,
    ) -> np.ndarray:
        """Create completely random missing values (MCAR case).

        Parameters
        ----------
        shape :
            Shape of the input data.

        p :
            The probability that values may be masked as missing completely at random.
            Note that the values are randomly selected no matter if they are originally missing or observed.
            If the selected values are originally missing, they will be kept as missing.
            If the selected values are originally observed, they will be masked as missing.
            Therefore, if the given X already contains missing data, the final missing rate in the output X could be
            in range [original_missing_rate, original_missing_rate+rate], but not strictly equal to
            `original_missing_rate+rate`. Because the selected values to be artificially masked out may be originally
            missing, and the masking operation on the values will do nothing.

        Returns
        -------
        mask :
            A mask with the same shape as the input data.
            The mask is a boolean array with True indicating missing values and False indicating observed

        """
        assert 0 < p < 1, f"p must be in range (0, 1), but got {p}"

        mask = _mcar(shape, p)

        return mask
