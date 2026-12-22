"""Unit tests for polycrystal.slip.slipcrystal.SlipCrystal."""
import pytest
import numpy as np

from polycrystal.orientations import crystalsymmetry
from polycrystal.slip.slipcrystal import SlipCrystal
from polycrystal.slip.slipgroup import SlipGroup
from polycrystal.slip.slip_groups import get_group
from polycrystal.slip.slip_models import (
    AF_SingleHardness,
    AF_SingleHardnessParameters,
    AF_ZeroBackStress,
    AF_ZeroBackStressParameters,
    ArmstrongFrederick,
    ArmstrongFrederickParameters,
)


@pytest.fixture
def afsh_model():
    params = AF_SingleHardnessParameters(
        gamma_dot_0=0.1, m=0.5, H=100.0, H_d=1.0
    )
    return AF_SingleHardness(params)


@pytest.fixture
def afzb_model():
    params = AF_ZeroBackStressParameters(
        gamma_dot_0=0.1, m=0.5, H=100.0, H_d=1.0, q12=1.2
    )
    return AF_ZeroBackStress(params)


@pytest.fixture
def af_model():
    params = ArmstrongFrederickParameters(
        gamma_dot_0=0.1, m=0.5, H=100.0, H_d=1.0, A=50.0, A_d=2.0, q12=1.2
    )
    return ArmstrongFrederick(params)


@pytest.fixture
def fcc_group():
    return get_group("fcc")


@pytest.fixture
def bcc_group():
    return get_group("bcc")


@pytest.fixture
def hcp_groups():
    cbya = 1.588
    return [
        get_group("hcp:basal", cbya=cbya),
        get_group("hcp:prismatic", cbya=cbya),
        get_group("hcp:pyramidal_c+a", cbya=cbya),
    ]


@pytest.fixture
def single_ss_crystal(afsh_model):
    id_symm = crystalsymmetry.get_symmetries("identity")
    group = SlipGroup([1, 0, 0], [0, 1, 0], id_symm)
    return SlipCrystal([group], afsh_model)


class TestSlipCrystalInitAndProperties:
    """Tests for SlipCrystal initialization, multi-group stacking, and properties."""

    def test_single_group_properties(self, fcc_group, afzb_model):
        crystal = SlipCrystal([fcc_group], afzb_model)
        assert crystal.groups == [fcc_group]
        assert crystal.model is afzb_model
        assert crystal.num_slipsys == 12
        assert crystal.schmid.shape == (12, 3, 3)
        assert crystal.schmid_5.shape == (12, 5)
        assert np.allclose(crystal.schmid, fcc_group.schmid)

    def test_multiple_equal_size_groups(self, fcc_group, bcc_group, afzb_model):
        """Verify multiple equal-size groups stack along axis 0 (vstack, not hstack)."""
        crystal = SlipCrystal([fcc_group, bcc_group], afzb_model)
        assert crystal.num_slipsys == 24
        assert crystal.schmid.shape == (24, 3, 3)
        assert crystal.schmid_5.shape == (24, 5)
        assert np.allclose(crystal.schmid[:12], fcc_group.schmid)
        assert np.allclose(crystal.schmid[12:], bcc_group.schmid)

    def test_multiple_unequal_size_groups(self, hcp_groups, afzb_model):
        """Verify multiple unequal-size groups (e.g. HCP basal+prismatic+pyr<c+a>) stack cleanly."""
        crystal = SlipCrystal(hcp_groups, afzb_model)
        expected_counts = [len(g.schmid) for g in hcp_groups]
        total = sum(expected_counts)
        assert total == 3 + 3 + 12
        assert crystal.num_slipsys == total
        assert crystal.schmid.shape == (total, 3, 3)
        assert crystal.schmid_5.shape == (total, 5)
        assert np.allclose(crystal.schmid, np.vstack([g.schmid for g in hcp_groups]))

    def test_num_statevar_by_model(self, fcc_group, afsh_model, afzb_model, af_model):
        assert SlipCrystal([fcc_group], afsh_model).num_statevar == 1
        assert SlipCrystal([fcc_group], afzb_model).num_statevar == 12
        assert SlipCrystal([fcc_group], af_model).num_statevar == 24

    def test_num_statevar_multigroup(self, hcp_groups, afzb_model, af_model):
        n = sum(len(g.schmid) for g in hcp_groups)
        assert SlipCrystal(hcp_groups, afzb_model).num_statevar == n
        assert SlipCrystal(hcp_groups, af_model).num_statevar == 2 * n


class TestSlipCrystalMechanics:
    """Tests for resolved_shear_stress and velocity_gradient."""

    def test_resolved_shear_stress_single_system(self, single_ss_crystal):
        cstress = np.array([[[1.0, 2.0, 3.0], [2.0, 5.0, 6.0], [3.0, 6.0, 9.0]]])
        rss = single_ss_crystal.resolved_shear_stress(cstress)
        assert rss.shape == (1, 1)
        assert np.allclose(rss, [[2.0]])

    def test_resolved_shear_stress_hydrostatic_is_zero(self, fcc_group, afzb_model):
        crystal = SlipCrystal([fcc_group], afzb_model)
        cstress = np.stack([100.0 * np.eye(3), -250.0 * np.eye(3)])
        rss = crystal.resolved_shear_stress(cstress)
        assert rss.shape == (2, 12)
        assert np.allclose(rss, 0.0)

    def test_resolved_shear_stress_hydrostatic_invariance(self, hcp_groups, afzb_model):
        """Adding any hydrostatic pressure does not change resolved shear stress."""
        crystal = SlipCrystal(hcp_groups, afzb_model)
        rng = np.random.default_rng(42)
        a = rng.standard_normal((5, 3, 3))
        cstress = 0.5 * (a + a.transpose((0, 2, 1)))
        pressure = rng.uniform(-500.0, 500.0, size=(5, 1, 1)) * np.eye(3)

        rss_base = crystal.resolved_shear_stress(cstress)
        rss_with_p = crystal.resolved_shear_stress(cstress + pressure)
        assert rss_base.shape == (5, crystal.num_slipsys)
        assert np.allclose(rss_base, rss_with_p)

    def test_resolved_shear_stress_multigroup_concatenation(
        self, fcc_group, bcc_group, afzb_model
    ):
        c_fcc = SlipCrystal([fcc_group], afzb_model)
        c_bcc = SlipCrystal([bcc_group], afzb_model)
        c_both = SlipCrystal([fcc_group, bcc_group], afzb_model)

        cstress = np.array([
            np.diag([200.0, -100.0, -100.0]),
            np.array([[0.0, 150.0, 0.0], [150.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        ])
        rss_both = c_both.resolved_shear_stress(cstress)
        rss_split = np.hstack([
            c_fcc.resolved_shear_stress(cstress),
            c_bcc.resolved_shear_stress(cstress),
        ])
        assert np.allclose(rss_both, rss_split)

    def test_velocity_gradient_single_system(self, single_ss_crystal):
        gdots = np.array([[2.5]])
        vg = single_ss_crystal.velocity_gradient(gdots)
        expected = np.array([[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        assert vg.shape == (1, 3, 3)
        assert np.allclose(vg, expected)

    def test_velocity_gradient_isochoric_and_additive(self, fcc_group, bcc_group, afzb_model):
        c_fcc = SlipCrystal([fcc_group], afzb_model)
        c_bcc = SlipCrystal([bcc_group], afzb_model)
        c_both = SlipCrystal([fcc_group, bcc_group], afzb_model)

        rng = np.random.default_rng(7)
        gdots = rng.standard_normal((4, 24))

        vg_both = c_both.velocity_gradient(gdots)
        assert vg_both.shape == (4, 3, 3)

        # Plastic flow is volume-preserving: tr(Lp) == 0
        traces = np.trace(vg_both, axis1=1, axis2=2)
        assert np.allclose(traces, 0.0)

        # Additivity across slip groups
        vg_sum = (
            c_fcc.velocity_gradient(gdots[:, :12])
            + c_bcc.velocity_gradient(gdots[:, 12:])
        )
        assert np.allclose(vg_both, vg_sum)


class TestSlipCrystalGet:
    """Tests for SlipCrystal.get selective computation."""

    def test_get_defaults_all_none(self, fcc_group, afzb_model):
        crystal = SlipCrystal([fcc_group], afzb_model)
        cstress = np.zeros((2, 3, 3))
        state = np.ones((2, crystal.num_statevar))
        data = crystal.get(cstress, state)
        assert data.resolved_shear_stress is None
        assert data.gamma_dots is None
        assert data.velocity_gradient is None
        assert data.state_derivative is None

    def test_get_rss_only(self, fcc_group, afzb_model):
        crystal = SlipCrystal([fcc_group], afzb_model)
        cstress = np.array([np.diag([100.0, -50.0, -50.0])])
        state = np.ones((1, crystal.num_statevar))
        data = crystal.get(cstress, state, resolved_shear_stress=True)
        assert data.resolved_shear_stress is not None
        assert np.allclose(data.resolved_shear_stress, crystal.resolved_shear_stress(cstress))
        assert data.gamma_dots is None
        assert data.velocity_gradient is None
        assert data.state_derivative is None

    def test_get_all_fields_multigroup(self, hcp_groups, af_model):
        crystal = SlipCrystal(hcp_groups, af_model)
        npts = 3
        rng = np.random.default_rng(123)
        a = rng.standard_normal((npts, 3, 3)) * 100.0
        cstress = 0.5 * (a + a.transpose((0, 2, 1)))
        state = np.ones((npts, crystal.num_statevar)) * 50.0

        data = crystal.get(
            cstress,
            state,
            resolved_shear_stress=True,
            gamma_dots=True,
            velocity_gradient=True,
            state_derivative=True,
        )
        assert data.resolved_shear_stress.shape == (npts, crystal.num_slipsys)
        assert data.gamma_dots.shape == (npts, crystal.num_slipsys)
        assert data.velocity_gradient.shape == (npts, 3, 3)
        assert data.state_derivative.shape == (npts, crystal.num_statevar)
        assert np.allclose(
            data.velocity_gradient, crystal.velocity_gradient(data.gamma_dots)
        )

    def test_get_vg_and_sd_without_gamma_dots(self, fcc_group, afzb_model):
        crystal = SlipCrystal([fcc_group], afzb_model)
        cstress = np.array([np.diag([200.0, -100.0, -100.0]), np.zeros((3, 3))])
        state = np.ones((2, crystal.num_statevar)) * 100.0

        data = crystal.get(
            cstress, state, velocity_gradient=True, state_derivative=True
        )
        assert data.resolved_shear_stress is None
        assert data.gamma_dots is None
        assert data.velocity_gradient.shape == (2, 3, 3)
        assert data.state_derivative.shape == (2, crystal.num_statevar)
        assert np.allclose(data.velocity_gradient[1], 0.0)
        assert np.allclose(data.state_derivative[1], 0.0)
