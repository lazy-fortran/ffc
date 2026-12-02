! fo: dispatcher
module ffc_case_test_session_type_extends_compiler
    implicit none
    private
    public :: case_test_session_type_extends_compiler
    interface
        subroutine case_test_session_type_extends_compiler()
        end subroutine case_test_session_type_extends_compiler
    end interface
end module ffc_case_test_session_type_extends_compiler

subroutine case_test_session_type_extends_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_error_contains, &
        expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session type extends compiler test ==='

    all_passed = .true.
    if (.not. test_parent_first_layout()) all_passed = .false.
    if (.not. test_child_with_no_own_components()) all_passed = .false.
    if (.not. test_array_parent_component_on_child()) all_passed = .false.
    if (.not. test_inherited_type_bound_call()) all_passed = .false.
    if (.not. test_child_overrides_parent_binding()) all_passed = .false.
    if (.not. test_child_adds_own_binding()) all_passed = .false.
    if (.not. test_missing_parent_diagnostic()) all_passed = .false.
    if (.not. test_parent_component_access()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: type extension lowers through direct LIRIC'

contains

    logical function test_parent_first_layout()
        ! The child lays the parent component first, then its own; writing both
        ! and reading both back proves the two slots do not alias (#248 B6a).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: a'//new_line('a')// &
            '    integer :: b'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            '  type, extends(base_t) :: child_t'//new_line('a')// &
            '    integer :: c'//new_line('a')// &
            '  end type child_t'//new_line('a')// &
            '  type(child_t) :: x'//new_line('a')// &
            '  x%a = 1'//new_line('a')// &
            '  x%b = 2'//new_line('a')// &
            '  x%c = 4'//new_line('a')// &
            '  stop x%a + x%b * 4 + x%c * 16'//new_line('a')// &
            'end program main'

        ! 1 + 8 + 64 = 73; distinct positional weights catch any slot aliasing.
        test_parent_first_layout = expect_exit_status( &
            source, 73, scratch_path('ffc_extends_layout_test'))
    end function test_parent_first_layout

    logical function test_child_with_no_own_components()
        ! A child that adds no components still inherits the parent's storage
        ! and the parent component is reachable on the child instance.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: v'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            '  type, extends(base_t) :: child_t'//new_line('a')// &
            '  end type child_t'//new_line('a')// &
            '  type(child_t) :: x'//new_line('a')// &
            '  x%v = 42'//new_line('a')// &
            '  stop x%v'//new_line('a')// &
            'end program main'

        test_child_with_no_own_components = expect_exit_status( &
            source, 42, scratch_path('ffc_extends_empty_child_test'))
    end function test_child_with_no_own_components

    logical function test_array_parent_component_on_child()
        ! An inherited array component keeps its element count in the child
        ! layout and stays addressable element-by-element.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: arr(3)'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            '  type, extends(base_t) :: child_t'//new_line('a')// &
            '    integer :: tail'//new_line('a')// &
            '  end type child_t'//new_line('a')// &
            '  type(child_t) :: x'//new_line('a')// &
            '  x%arr(1) = 5'//new_line('a')// &
            '  x%arr(3) = 9'//new_line('a')// &
            '  x%tail = 1'//new_line('a')// &
            '  stop x%arr(1) + x%arr(3) + x%tail'//new_line('a')// &
            'end program main'

        ! 5 + 9 + 1 = 15
        test_array_parent_component_on_child = expect_exit_status( &
            source, 15, scratch_path('ffc_extends_array_test'))
    end function test_array_parent_component_on_child

    logical function test_inherited_type_bound_call()
        ! A parent type-bound procedure is callable on a child instance via the
        ! inherited static binding (default pass routes the child as the object).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: n'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: get => base_get'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            '  type, extends(base_t) :: child_t'//new_line('a')// &
            '    integer :: extra'//new_line('a')// &
            '  end type child_t'//new_line('a')// &
            '  type(child_t) :: c'//new_line('a')// &
            '  c%n = 8'//new_line('a')// &
            '  stop c%get()'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function base_get(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    base_get = self%n'//new_line('a')// &
            '  end function base_get'//new_line('a')// &
            'end program main'

        test_inherited_type_bound_call = expect_exit_status( &
            source, 8, scratch_path('ffc_extends_tbp_test'))
    end function test_inherited_type_bound_call

    logical function test_child_overrides_parent_binding()
        ! A child may redeclare a parent binding with its own implementation
        ! (static override, #248 B6b). The call on a child instance routes
        ! to the child's implementation, not the parent's.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: v'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: get => base_get'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            '  type, extends(base_t) :: child_t'//new_line('a')// &
            '    integer :: extra'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: get => child_get'//new_line('a')// &
            '  end type child_t'//new_line('a')// &
            '  type(child_t) :: c'//new_line('a')// &
            '  c%v = 3'//new_line('a')// &
            '  c%extra = 10'//new_line('a')// &
            '  stop c%get()'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function base_get(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    base_get = self%v'//new_line('a')// &
            '  end function base_get'//new_line('a')// &
            '  integer function child_get(self)'//new_line('a')// &
            '    type(child_t), intent(in) :: self'//new_line('a')// &
            '    child_get = self%v + self%extra'//new_line('a')// &
            '  end function child_get'//new_line('a')// &
            'end program main'

        ! child_get returns 3 + 10 = 13; base_get would return 3.
        test_child_overrides_parent_binding = expect_exit_status( &
            source, 13, scratch_path('ffc_extends_override_test'))
    end function test_child_overrides_parent_binding

    logical function test_child_adds_own_binding()
        ! A child type may define a brand-new binding (not present in the parent)
        ! alongside the inherited ones (#248 B6b).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: v'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: get => base_get'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            '  type, extends(base_t) :: child_t'//new_line('a')// &
            '    integer :: extra'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: get_extra => child_extra'//new_line('a')// &
            '  end type child_t'//new_line('a')// &
            '  type(child_t) :: c'//new_line('a')// &
            '  c%v = 5'//new_line('a')// &
            '  c%extra = 7'//new_line('a')// &
            '  stop c%get() + c%get_extra()'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function base_get(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    base_get = self%v'//new_line('a')// &
            '  end function base_get'//new_line('a')// &
            '  integer function child_extra(self)'//new_line('a')// &
            '    type(child_t), intent(in) :: self'//new_line('a')// &
            '    child_extra = self%extra'//new_line('a')// &
            '  end function child_extra'//new_line('a')// &
            'end program main'

        ! get() returns 5, get_extra() returns 7; total = 12.
        test_child_adds_own_binding = expect_exit_status( &
            source, 12, scratch_path('ffc_extends_new_binding_test'))
    end function test_child_adds_own_binding

    logical function test_missing_parent_diagnostic()
        ! Extending a type that was never defined is a clear diagnostic.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type, extends(nope_t) :: child_t'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '  end type child_t'//new_line('a')// &
            '  type(child_t) :: c'//new_line('a')// &
            '  c%x = 1'//new_line('a')// &
            '  stop c%x'//new_line('a')// &
            'end program main'

        test_missing_parent_diagnostic = expect_error_contains( &
            source, 'Parent type not found', &
            scratch_path('ffc_extends_missing_parent_test'))
    end function test_missing_parent_diagnostic

    logical function test_parent_component_access()
        ! c%base and c%mid%base name the parent components of a two-level
        ! extension (F2023 7.5.7.2). Reads and writes through them reach the
        ! inherited components.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: base'//new_line('a')// &
            '    integer :: i = 0'//new_line('a')// &
            '    real :: x = 0.5'//new_line('a')// &
            '  end type base'//new_line('a')// &
            '  type, extends(base) :: mid'//new_line('a')// &
            '    integer :: j = 0'//new_line('a')// &
            '  end type mid'//new_line('a')// &
            '  type, extends(mid) :: leaf'//new_line('a')// &
            '    integer :: k = 0'//new_line('a')// &
            '  end type leaf'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program p'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(leaf) :: c'//new_line('a')// &
            '  type(mid) :: d'//new_line('a')// &
            '  c%i = 1'//new_line('a')// &
            '  c%j = 2'//new_line('a')// &
            '  c%k = 3'//new_line('a')// &
            '  c%base%i = c%base%i + 10'//new_line('a')// &
            '  c%mid%j = c%mid%j * 5'//new_line('a')// &
            '  c%mid%base%x = 2.25'//new_line('a')// &
            '  d%base%i = 7'//new_line('a')// &
            '  print *, c%i, c%j, c%k, c%x'//new_line('a')// &
            '  print *, c%base%i, c%mid%j, c%mid%base%x, c%mid%i'//new_line('a')// &
            '  print *, d%i, d%base%i'//new_line('a')// &
            'end program p'

        test_parent_component_access = &
            expect_output_matches_gfortran(source, 'parent_component_access')
    end function test_parent_component_access

end subroutine case_test_session_type_extends_compiler
