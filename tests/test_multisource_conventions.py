import numpy as np

from src.multisource import _replace_weak_grid_points, localization_dictionary


def test_sdu_deletes_active_magnitudes_not_signed_values():
    grid=np.arange(10.).reshape(5,2)
    positions=np.array([[100.,100.],[200.,200.]])
    changed=_replace_weak_grid_points(grid,np.array([-10.,2.,-3.,0.,1e-14]),positions)
    expected=grid.copy();expected[[1,2]]=positions
    np.testing.assert_array_equal(changed,expected)


def test_sdu_insufficient_active_support_uses_full_grid_magnitudes():
    grid=np.arange(8.).reshape(4,2)
    positions=np.array([[100.,100.],[200.,200.]])
    changed=_replace_weak_grid_points(grid,np.array([10.,0.,1e-14,1e-13]),positions)
    expected=grid.copy();expected[[1,2]]=positions
    np.testing.assert_array_equal(changed,expected)


def test_distance_floor_is_continuous_with_unequal_one_sided_derivatives():
    h=1e-6;alpha=2.5
    values=localization_dictionary([[0.,0.]],[[1-h,0.],[1.,0.],[1+h,0.]],alpha)[0]
    assert values[0]==values[1]==1.
    assert abs(values[2]-values[1])<3*h
    assert (values[1]-values[0])/h==0.
    np.testing.assert_allclose((values[2]-values[1])/h,-alpha,rtol=1e-5)
