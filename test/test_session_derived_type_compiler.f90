! fo: dispatcher
module ffc_case_test_session_derived_type_compiler
    implicit none
    private
    public :: case_test_session_derived_type_compiler
    interface
        subroutine case_test_session_derived_type_compiler()
        end subroutine case_test_session_derived_type_compiler
    end interface
end module ffc_case_test_session_derived_type_compiler

subroutine case_test_session_derived_type_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output, &
        expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session derived type compiler test ==='

    all_passed = .true.
    if (.not. test_component_slots()) all_passed = .false.
    if (.not. test_two_variables_do_not_alias()) all_passed = .false.
    if (.not. test_component_stop_code()) all_passed = .false.
    if (.not. test_real_component_diagnostic()) all_passed = .false.
    if (.not. test_nested_component_access()) all_passed = .false.
    if (.not. test_scalar_constructor()) all_passed = .false.
    if (.not. test_inheritance_parent_component()) all_passed = .false.
    if (.not. test_type_bound_binding_compiles()) all_passed = .false.
    if (.not. test_generic_binding_dispatch()) all_passed = .false.
    if (.not. test_final_binding_ignored()) all_passed = .false.
    if (.not. test_nested_component_default_propagates()) all_passed = .false.
    if (.not. test_nested_component_default_constructor()) all_passed = .false.
    if (.not. test_component_default_initialiser()) all_passed = .false.
    if (.not. test_component_default_overridden()) all_passed = .false.
    if (.not. test_array_component_assignment_and_read()) all_passed = .false.
    if (.not. test_array_component_with_parameter_size()) all_passed = .false.
    if (.not. test_array_component_mixed_with_scalar()) all_passed = .false.
    if (.not. test_function_returns_derived()) all_passed = .false.
    if (.not. test_function_returns_derived_with_arg()) all_passed = .false.
    if (.not. test_type_bound_subroutine_call()) all_passed = .false.
    if (.not. test_type_bound_integer_function_call()) all_passed = .false.
    if (.not. test_pass_name_routes_self_to_second_arg()) all_passed = .false.
    if (.not. test_derived_subobject_values()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: derived types lower through direct LIRIC'

contains

    logical function test_pass_name_routes_self_to_second_arg()
        ! procedure, pass(other) :: m => fn; a%m(b) invokes fn(b, a).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: t_t'//new_line('a')// &
            '    integer :: v'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure, pass(other) :: m => fn'//new_line('a')// &
            '  end type t_t'//new_line('a')// &
            '  type(t_t) :: a'//new_line('a')// &
            '  a%v = 4'//new_line('a')// &
            '  stop a%m(10)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function fn(x, other)'//new_line('a')// &
            '    integer, intent(in) :: x'//new_line('a')// &
            '    type(t_t), intent(in) :: other'//new_line('a')// &
            '    fn = x + other%v'//new_line('a')// &
            '  end function fn'//new_line('a')// &
            'end program main'

        ! 10 + 4 = 14, proving `a` landed at the `other` (second) position.
        test_pass_name_routes_self_to_second_arg = expect_exit_status( &
            source, 14, scratch_path('ffc_session_pass_name_test'))
    end function test_pass_name_routes_self_to_second_arg

    logical function test_type_bound_subroutine_call()
        ! obj%m() invokes m_impl(obj) (default pass: obj is the first arg).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: box_t'//new_line('a')// &
            '    integer :: v'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: stash => box_stash'//new_line('a')// &
            '  end type box_t'//new_line('a')// &
            '  type(box_t) :: b'//new_line('a')// &
            '  b%v = 3'//new_line('a')// &
            '  call b%stash()'//new_line('a')// &
            '  stop 0'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine box_stash(self)'//new_line('a')// &
            '    type(box_t), intent(in) :: self'//new_line('a')// &
            '    stop self%v'//new_line('a')// &
            '  end subroutine box_stash'//new_line('a')// &
            'end program main'

        test_type_bound_subroutine_call = expect_exit_status( &
            source, 3, scratch_path('ffc_session_tbp_sub_test'))
    end function test_type_bound_subroutine_call

    logical function test_type_bound_integer_function_call()
        ! obj%get() returns an integer via get_impl(obj).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: counter_t'//new_line('a')// &
            '    integer :: n'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: get => counter_get'//new_line('a')// &
            '  end type counter_t'//new_line('a')// &
            '  type(counter_t) :: c'//new_line('a')// &
            '  c%n = 7'//new_line('a')// &
            '  stop c%get()'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function counter_get(self)'//new_line('a')// &
            '    type(counter_t), intent(in) :: self'//new_line('a')// &
            '    counter_get = self%n'//new_line('a')// &
            '  end function counter_get'//new_line('a')// &
            'end program main'

        test_type_bound_integer_function_call = expect_exit_status( &
            source, 7, scratch_path('ffc_session_tbp_fn_test'))
    end function test_type_bound_integer_function_call

    logical function test_component_slots()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: cell_t'//new_line('a')// &
            '    integer :: lo'//new_line('a')// &
            '    integer :: mid'//new_line('a')// &
            '    integer :: hi'//new_line('a')// &
            '  end type cell_t'//new_line('a')// &
            '  type(cell_t) :: node'//new_line('a')// &
            '  node%lo = 4'//new_line('a')// &
            '  node%mid = 6'//new_line('a')// &
            '  node%hi = node%lo + node%mid'//new_line('a')// &
            '  print *, node%lo + node%mid + node%hi'// &
            new_line('a')// &
            'end program main'

        test_component_slots = expect_output(source, '          20'//new_line('a'), &
            scratch_path('ffc_session_derived_slots_test'))
    end function test_component_slots

    logical function test_two_variables_do_not_alias()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: pair_t'//new_line('a')// &
            '    integer :: left'//new_line('a')// &
            '    integer :: right'//new_line('a')// &
            '  end type pair_t'//new_line('a')// &
            '  type(pair_t) :: first'//new_line('a')// &
            '  type(pair_t) :: second'//new_line('a')// &
            '  first%left = 3'//new_line('a')// &
            '  first%right = 8'//new_line('a')// &
            '  second%left = 11'//new_line('a')// &
            '  second%right = 13'//new_line('a')// &
            '  print *, first%left + second%right'// &
            new_line('a')// &
            'end program main'

        test_two_variables_do_not_alias = expect_output( &
            source, '          16'//new_line('a'), &
            scratch_path('ffc_session_derived_alias_test'))
    end function test_two_variables_do_not_alias

    logical function test_component_stop_code()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: status_t'//new_line('a')// &
            '    integer :: code'//new_line('a')// &
            '  end type status_t'//new_line('a')// &
            '  type(status_t) :: result'//new_line('a')// &
            '  result%code = 7'//new_line('a')// &
            '  stop result%code'//new_line('a')// &
            'end program main'

        test_component_stop_code = expect_exit_status( &
            source, 7, &
            scratch_path('ffc_session_derived_stop_test'))
    end function test_component_stop_code

    logical function test_real_component_diagnostic()
        ! Real scalar components round-trip through the i32-slot layout: store a
        ! real value and print it back with the real format.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: sample_t'//new_line('a')// &
            '    real :: value'//new_line('a')// &
            '  end type sample_t'//new_line('a')// &
            '  type(sample_t) :: s'//new_line('a')// &
            '  s%value = 7.0'//new_line('a')// &
            '  print *, s%value'//new_line('a')// &
            'end program main'

        test_real_component_diagnostic = expect_output( &
            source, '   7.00000000    '//new_line('a'), &
            scratch_path('ffc_session_derived_real_test'))
    end function test_real_component_diagnostic

    logical function test_nested_component_access()
        ! A scalar nested derived component lives inline in the parent's flat
        ! slot layout; x%inner%value reads and writes through the cumulative
        ! slot offset.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: inner_t'//new_line('a')// &
            '    integer :: value'//new_line('a')// &
            '  end type inner_t'//new_line('a')// &
            '  type :: outer_t'//new_line('a')// &
            '    type(inner_t) :: inner'//new_line('a')// &
            '    integer :: tag'//new_line('a')// &
            '  end type outer_t'//new_line('a')// &
            '  type(outer_t) :: obj'//new_line('a')// &
            '  obj%inner%value = 42'//new_line('a')// &
            '  obj%tag = 7'//new_line('a')// &
            '  print *, obj%inner%value + obj%tag'// &
            new_line('a')// &
            'end program main'

        test_nested_component_access = expect_output( &
            source, '          49'//new_line('a'), &
            scratch_path('ffc_session_derived_nested_test'))
    end function test_nested_component_access

    logical function test_scalar_constructor()
        ! item = item_t(4): a scalar integer structure constructor stores its
        ! positional argument into the single component.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: item_t'//new_line('a')// &
            '    integer :: count'//new_line('a')// &
            '  end type item_t'//new_line('a')// &
            '  type(item_t) :: item'//new_line('a')// &
            '  item = item_t(4)'//new_line('a')// &
            '  stop item%count'//new_line('a')// &
            'end program main'

        test_scalar_constructor = expect_exit_status( &
            source, 4, scratch_path('ffc_session_derived_constructor_test'))
    end function test_scalar_constructor

    logical function test_inheritance_parent_component()
        ! A child that extends a parent inherits the parent's component; the
        ! parent component is reachable on a child instance (#248 B6a).
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: code'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            '  type, extends(base_t) :: child_t'// &
            new_line('a')// &
            '    integer :: extra'//new_line('a')// &
            '  end type child_t'//new_line('a')// &
            '  type(child_t) :: c'//new_line('a')// &
            '  c%code = 6'//new_line('a')// &
            '  c%extra = 3'//new_line('a')// &
            '  stop c%code + c%extra'//new_line('a')// &
            'end program main'

        test_inheritance_parent_component = expect_exit_status( &
            source, 9, &
            scratch_path('ffc_session_derived_extends_test'))
    end function test_inheritance_parent_component

    logical function test_type_bound_binding_compiles()
        ! A plain procedure binding is recorded (not yet lowered as a call,
        ! #146), so a type carrying one compiles and its data is usable.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: counter_t'//new_line('a')// &
            '    integer :: n'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: bump => bump_impl'// &
            new_line('a')// &
            '  end type counter_t'//new_line('a')// &
            '  type(counter_t) :: c'//new_line('a')// &
            '  c%n = 5'//new_line('a')// &
            '  stop c%n'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine bump_impl(x)'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '    x = x + 1'//new_line('a')// &
            '  end subroutine bump_impl'//new_line('a')// &
            'end program main'

        test_type_bound_binding_compiles = expect_exit_status( &
            source, 5, &
            scratch_path('ffc_session_derived_bound_test'))
    end function test_type_bound_binding_compiles

    logical function test_component_default_initialiser()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: t'//new_line('a')// &
            '    integer :: x = 5'//new_line('a')// &
            '  end type t'//new_line('a')// &
            '  type(t) :: a'//new_line('a')// &
            '  stop a%x'//new_line('a')// &
            'end program main'

        test_component_default_initialiser = expect_exit_status( &
            source, 5, scratch_path('ffc_session_comp_default_test'))
    end function test_component_default_initialiser

    logical function test_component_default_overridden()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: t'//new_line('a')// &
            '    integer :: x = 5'//new_line('a')// &
            '    integer :: y = 10'//new_line('a')// &
            '  end type t'//new_line('a')// &
            '  type(t) :: a'//new_line('a')// &
            '  a%x = 1'//new_line('a')// &
            '  stop a%x + a%y'//new_line('a')// &
            'end program main'

        ! x overridden to 1, y keeps its default 10 -> 11
        test_component_default_overridden = expect_exit_status( &
            source, 11, scratch_path('ffc_session_comp_default_over_test'))
    end function test_component_default_overridden

    logical function test_array_component_assignment_and_read()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: t'//new_line('a')// &
            '    integer :: a(3)'//new_line('a')// &
            '  end type t'//new_line('a')// &
            '  type(t) :: x'//new_line('a')// &
            '  x%a(1) = 7'//new_line('a')// &
            '  x%a(2) = 8'//new_line('a')// &
            '  x%a(3) = 9'//new_line('a')// &
            '  stop x%a(2)'//new_line('a')// &
            'end program main'

        test_array_component_assignment_and_read = expect_exit_status( &
            source, 8, scratch_path('ffc_session_arraycomp_test'))
    end function test_array_component_assignment_and_read

    logical function test_array_component_with_parameter_size()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer, parameter :: n = 3'// &
            new_line('a')// &
            '  type :: t'//new_line('a')// &
            '    integer :: a(n)'//new_line('a')// &
            '  end type t'//new_line('a')// &
            '  type(t) :: x'//new_line('a')// &
            '  x%a(1) = 4'//new_line('a')// &
            '  x%a(3) = 6'//new_line('a')// &
            '  stop x%a(1) + x%a(3)'//new_line('a')// &
            'end program main'

        test_array_component_with_parameter_size = expect_exit_status( &
            source, 10, scratch_path('ffc_session_arraycomp_param_test'))
    end function test_array_component_with_parameter_size

    logical function test_array_component_mixed_with_scalar()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: t'//new_line('a')// &
            '    integer :: a(2)'//new_line('a')// &
            '    integer :: s'//new_line('a')// &
            '  end type t'//new_line('a')// &
            '  type(t) :: x'//new_line('a')// &
            '  x%a(1) = 1'//new_line('a')// &
            '  x%a(2) = 2'//new_line('a')// &
            '  x%s = 100'//new_line('a')// &
            '  stop x%a(1) + x%a(2) + x%s'//new_line('a')// &
            'end program main'

        test_array_component_mixed_with_scalar = expect_exit_status( &
            source, 103, scratch_path('ffc_session_arraycomp_mixed_test'))
    end function test_array_component_mixed_with_scalar

    logical function test_function_returns_derived()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: point_t'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '    integer :: y'//new_line('a')// &
            '  end type point_t'//new_line('a')// &
            '  type(point_t) :: q'//new_line('a')// &
            '  q = make_point()'//new_line('a')// &
            '  stop q%x + q%y'//new_line('a')// &
            'contains'//new_line('a')// &
            '  function make_point() result(p)'// &
            new_line('a')// &
            '    type(point_t) :: p'//new_line('a')// &
            '    p%x = 1'//new_line('a')// &
            '    p%y = 2'//new_line('a')// &
            '  end function make_point'//new_line('a')// &
            'end program main'

        test_function_returns_derived = expect_exit_status( &
            source, 3, scratch_path('ffc_session_derived_return_test'))
    end function test_function_returns_derived

    logical function test_function_returns_derived_with_arg()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: box_t'//new_line('a')// &
            '    integer :: lo'//new_line('a')// &
            '    integer :: hi'//new_line('a')// &
            '  end type box_t'//new_line('a')// &
            '  type(box_t) :: b'//new_line('a')// &
            '  b = make_box(5)'//new_line('a')// &
            '  stop b%lo + b%hi'//new_line('a')// &
            'contains'//new_line('a')// &
            '  function make_box(n) result(r)'// &
            new_line('a')// &
            '    integer, intent(in) :: n'//new_line('a')// &
            '    type(box_t) :: r'//new_line('a')// &
            '    r%lo = n'//new_line('a')// &
            '    r%hi = n * 2'//new_line('a')// &
            '  end function make_box'//new_line('a')// &
            'end program main'

        ! 5 + 10 -> 15
        test_function_returns_derived_with_arg = expect_exit_status( &
            source, 15, scratch_path('ffc_session_derived_return_arg_test'))
    end function test_function_returns_derived_with_arg

    logical function test_generic_binding_dispatch()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: t'//new_line('a')// &
            '    integer :: n'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    generic :: g => f1, f2'//new_line('a')// &
            '    procedure :: f1'//new_line('a')// &
            '    procedure :: f2'//new_line('a')// &
            '  end type t'//new_line('a')// &
            '  type(t) :: x'//new_line('a')// &
            '  x%n = 1'//new_line('a')// &
            '  call x%g(2)'//new_line('a')// &
            '  call x%g(2, 3)'//new_line('a')// &
            '  stop x%n'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine f1(self, n)'//new_line('a')// &
            '    class(t), intent(inout) :: self'//new_line('a')// &
            '    integer, intent(in) :: n'//new_line('a')// &
            '    self%n = self%n + n'//new_line('a')// &
            '  end subroutine f1'//new_line('a')// &
            '  subroutine f2(self, n, m)'//new_line('a')// &
            '    class(t), intent(inout) :: self'//new_line('a')// &
            '    integer, intent(in) :: n, m'//new_line('a')// &
            '    self%n = self%n + n + m'//new_line('a')// &
            '  end subroutine f2'//new_line('a')// &
            'end program main'

        test_generic_binding_dispatch = expect_exit_status( &
            source, 8, scratch_path('ffc_session_generic_bound_test'))
    end function test_generic_binding_dispatch

    logical function test_final_binding_ignored()
        ! A type with a FINAL binding registers and lowers; ffc does not model
        ! finalisation, so the finaliser never runs but the type is usable.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: obj_t'//new_line('a')// &
            '    integer :: val = 0'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    final :: cleanup'//new_line('a')// &
            '  end type'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine cleanup(self)'//new_line('a')// &
            '    type(obj_t), intent(inout) :: self'//new_line('a')// &
            '    self%val = 0'//new_line('a')// &
            '  end subroutine'//new_line('a')// &
            'end module'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(obj_t) :: c'//new_line('a')// &
            '  c%val = 42'//new_line('a')// &
            '  stop c%val'//new_line('a')// &
            'end program main'

        test_final_binding_ignored = expect_exit_status( &
            source, 42, scratch_path('ffc_session_final_binding_test'))
    end function test_final_binding_ignored

    logical function test_nested_component_default_propagates()
        ! A nested derived component inherits the inner type's own component
        ! default: term%black%m must read the inner default 44, not zero.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: ansi'//new_line('a')// &
            '    integer :: m = 44'//new_line('a')// &
            '  end type'//new_line('a')// &
            '  type :: term'//new_line('a')// &
            '    type(ansi) :: black'//new_line('a')// &
            '  end type'//new_line('a')// &
            '  type(term) :: t'//new_line('a')// &
            '  stop t%black%m'//new_line('a')// &
            'end program main'

        test_nested_component_default_propagates = expect_exit_status( &
            source, 44, scratch_path('ffc_session_nested_default_test'))
    end function test_nested_component_default_propagates

    logical function test_nested_component_default_constructor()
        ! A bare inner() default-constructor initialiser on a nested component
        ! is accepted and equals default initialisation.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  type :: inside'//new_line('a')// &
            '    integer :: m = 7'//new_line('a')// &
            '  end type'//new_line('a')// &
            '  type :: wrapper'//new_line('a')// &
            '    type(inside) :: i = inside()'//new_line('a')// &
            '  end type'//new_line('a')// &
            '  type(wrapper) :: w'//new_line('a')// &
            '  w = wrapper()'//new_line('a')// &
            '  stop w%i%m'//new_line('a')// &
            'end program main'

        test_nested_component_default_constructor = expect_exit_status( &
            source, 7, scratch_path('ffc_session_nested_ctor_default_test'))
    end function test_nested_component_default_constructor

    logical function test_derived_subobject_values()
        ! Parent components, derived components and derived array elements
        ! are values, variables and actual arguments like whole variables.
        character(len=*), parameter :: source = &
            'module shapes'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: base'//new_line('a')// &
            '    integer :: i = 0'//new_line('a')// &
            '    real :: x = 0.5'//new_line('a')// &
            '  end type base'//new_line('a')// &
            '  type, extends(base) :: child'//new_line('a')// &
            '    integer :: j = 0'//new_line('a')// &
            '  end type child'//new_line('a')// &
            '  type :: holder'//new_line('a')// &
            '    type(base) :: b'//new_line('a')// &
            '    integer :: k = 3'//new_line('a')// &
            '  end type holder'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine show(b)'//new_line('a')// &
            '    type(base), intent(in) :: b'//new_line('a')// &
            '    print *, "show", b%i, b%x'//new_line('a')// &
            '  end subroutine show'//new_line('a')// &
            '  subroutine bump(b)'//new_line('a')// &
            '    class(base), intent(inout) :: b'//new_line('a')// &
            '    b%i = b%i + 100'//new_line('a')// &
            '  end subroutine bump'//new_line('a')// &
            'end module shapes'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use shapes'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(child) :: c'//new_line('a')// &
            '  type(base) :: b, arr(3)'//new_line('a')// &
            '  type(holder) :: h'//new_line('a')// &
            '  c%i = 4'//new_line('a')// &
            '  c%j = 9'//new_line('a')// &
            '  b = c%base'//new_line('a')// &
            '  print *, b%i, b%x'//new_line('a')// &
            '  call show(c%base)'//new_line('a')// &
            '  c%base = base(11, 1.5)'//new_line('a')// &
            '  print *, c%i, c%x, c%j'//new_line('a')// &
            '  h%b = c%base'//new_line('a')// &
            '  arr(2) = h%b'//new_line('a')// &
            '  arr(3) = base(7, 2.5)'//new_line('a')// &
            '  b = arr(3)'//new_line('a')// &
            '  print *, h%b%i, arr(2)%i, b%i, b%x, h%k'//new_line('a')// &
            '  call bump(arr(2))'//new_line('a')// &
            '  call bump(h%b)'//new_line('a')// &
            '  call show(arr(2))'//new_line('a')// &
            '  call show(h%b)'//new_line('a')// &
            'end program main'

        test_derived_subobject_values = expect_output_matches_gfortran(source, &
            'derived_subobject_values')
    end function test_derived_subobject_values

end subroutine case_test_session_derived_type_compiler
