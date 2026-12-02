! fo: dispatcher
module ffc_case_test_session_typebound_override_dispatch_compiler
    implicit none
    private
    public :: case_test_session_typebound_override_dispatch_compiler
    interface
        subroutine case_test_session_typebound_override_dispatch_compiler()
        end subroutine case_test_session_typebound_override_dispatch_compiler
    end interface
end module ffc_case_test_session_typebound_override_dispatch_compiler

subroutine case_test_session_typebound_override_dispatch_compiler()
    use ffc_test_support, only: scratch_path, expect_output, expect_output_matches_gfortran, &
        expect_error_contains, expect_exe_has_symbol
    implicit none
    save

    logical :: all_passed

    print *, '=== type-bound override dispatch tests ==='

    all_passed = .true.
    if (.not. test_override_dispatches_by_dynamic_type()) all_passed = .false.
    if (.not. test_inherited_binding_still_reaches_parent()) all_passed = .false.
    if (.not. test_three_level_hierarchy_picks_most_derived()) all_passed = .false.
    if (.not. test_function_binding_dispatches()) all_passed = .false.
    if (.not. test_identity_survives_repassing_before_dispatch()) &
        all_passed = .false.
    if (.not. test_monomorphic_receiver_stays_static()) all_passed = .false.
    if (.not. test_vtable_symbols_are_emitted()) all_passed = .false.
    if (.not. test_same_named_bound_types_do_not_collide()) all_passed = .false.
    if (.not. test_underscore_escape_boundaries_do_not_collide()) &
        all_passed = .false.
    if (.not. test_duplicate_binding_is_rejected()) all_passed = .false.
    if (.not. test_deferred_bindings_dispatch()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: type-bound override dispatch'

contains

    character(len=:) function hierarchy() result(text)
        ! base_t with two bindings; ext_t overrides only `speak`.
        allocatable :: text
        text = 'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: speak => base_speak'//new_line('a')// &
            '    procedure :: tag => base_tag'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            '  type, extends(base_t) :: ext_t'//new_line('a')// &
            '    integer :: y'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: speak => ext_speak'//new_line('a')// &
            '  end type ext_t'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine base_speak(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    print *, 100'//new_line('a')// &
            '  end subroutine base_speak'//new_line('a')// &
            '  subroutine ext_speak(self)'//new_line('a')// &
            '    class(ext_t), intent(in) :: self'//new_line('a')// &
            '    print *, 200'//new_line('a')// &
            '  end subroutine ext_speak'//new_line('a')// &
            '  subroutine base_tag(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    print *, 300'//new_line('a')// &
            '  end subroutine base_tag'//new_line('a')
    end function hierarchy

    logical function test_override_dispatches_by_dynamic_type()
        ! One class(base_t) dummy, two dynamic types: each call reaches the
        ! override of the value's dynamic type, not of the declared type.
        character(len=:), allocatable :: source

        source = hierarchy()// &
            '  subroutine run(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    call self%speak()'//new_line('a')// &
            '  end subroutine run'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(base_t) :: b'//new_line('a')// &
            '  type(ext_t) :: e'//new_line('a')// &
            '  b%x = 1'//new_line('a')// &
            '  e%x = 2'//new_line('a')// &
            '  e%y = 3'//new_line('a')// &
            '  call run(b)'//new_line('a')// &
            '  call run(e)'//new_line('a')// &
            'end program main'

        test_override_dispatches_by_dynamic_type = expect_output(source, &
            '         100'//new_line('a')//'         200'//new_line('a'), &
            scratch_path('ffc_tbp_override_dispatch'))
    end function test_override_dispatches_by_dynamic_type

    logical function test_inherited_binding_still_reaches_parent()
        ! `tag` is not overridden by ext_t, so both dynamic types dispatch to
        ! the inherited parent implementation through the same slot.
        character(len=:), allocatable :: source

        source = hierarchy()// &
            '  subroutine run(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    call self%tag()'//new_line('a')// &
            '  end subroutine run'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(base_t) :: b'//new_line('a')// &
            '  type(ext_t) :: e'//new_line('a')// &
            '  b%x = 1'//new_line('a')// &
            '  e%x = 2'//new_line('a')// &
            '  e%y = 3'//new_line('a')// &
            '  call run(b)'//new_line('a')// &
            '  call run(e)'//new_line('a')// &
            'end program main'

        test_inherited_binding_still_reaches_parent = expect_output(source, &
            '         300'//new_line('a')//'         300'//new_line('a'), &
            scratch_path('ffc_tbp_inherited_slot'))
    end function test_inherited_binding_still_reaches_parent

    logical function test_three_level_hierarchy_picks_most_derived()
        ! a_t -> b_t (no override) -> c_t (override). A b_t value must still
        ! reach a_t's implementation and a c_t value must reach c_t's, so the
        ! slot number is stable across two inheritance steps.
        character(len=:), allocatable :: source

        source = 'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: a_t'//new_line('a')// &
            '    integer :: v'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: who => a_who'//new_line('a')// &
            '  end type a_t'//new_line('a')// &
            '  type, extends(a_t) :: b_t'//new_line('a')// &
            '  end type b_t'//new_line('a')// &
            '  type, extends(b_t) :: c_t'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: who => c_who'//new_line('a')// &
            '  end type c_t'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine a_who(self)'//new_line('a')// &
            '    class(a_t), intent(in) :: self'//new_line('a')// &
            '    print *, 11'//new_line('a')// &
            '  end subroutine a_who'//new_line('a')// &
            '  subroutine c_who(self)'//new_line('a')// &
            '    class(c_t), intent(in) :: self'//new_line('a')// &
            '    print *, 33'//new_line('a')// &
            '  end subroutine c_who'//new_line('a')// &
            '  subroutine run(self)'//new_line('a')// &
            '    class(a_t), intent(in) :: self'//new_line('a')// &
            '    call self%who()'//new_line('a')// &
            '  end subroutine run'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(a_t) :: a'//new_line('a')// &
            '  type(b_t) :: b'//new_line('a')// &
            '  type(c_t) :: c'//new_line('a')// &
            '  a%v = 1'//new_line('a')// &
            '  b%v = 2'//new_line('a')// &
            '  c%v = 3'//new_line('a')// &
            '  call run(a)'//new_line('a')// &
            '  call run(b)'//new_line('a')// &
            '  call run(c)'//new_line('a')// &
            'end program main'

        test_three_level_hierarchy_picks_most_derived = expect_output(source, &
            '          11'//new_line('a')//'          11'//new_line('a')// &
            '          33'//new_line('a'), scratch_path('ffc_tbp_three_level'))
    end function test_three_level_hierarchy_picks_most_derived

    logical function test_function_binding_dispatches()
        ! A type-bound function used in an expression dispatches on the
        ! dynamic type too, so dispatch is not limited to subroutine calls.
        character(len=:), allocatable :: source

        source = 'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: code => base_code'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            '  type, extends(base_t) :: ext_t'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: code => ext_code'//new_line('a')// &
            '  end type ext_t'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function base_code(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    base_code = 7'//new_line('a')// &
            '  end function base_code'//new_line('a')// &
            '  integer function ext_code(self)'//new_line('a')// &
            '    class(ext_t), intent(in) :: self'//new_line('a')// &
            '    ext_code = 9'//new_line('a')// &
            '  end function ext_code'//new_line('a')// &
            '  subroutine run(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    print *, self%code()'//new_line('a')// &
            '  end subroutine run'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(base_t) :: b'//new_line('a')// &
            '  type(ext_t) :: e'//new_line('a')// &
            '  b%x = 1'//new_line('a')// &
            '  e%x = 2'//new_line('a')// &
            '  call run(b)'//new_line('a')// &
            '  call run(e)'//new_line('a')// &
            'end program main'

        test_function_binding_dispatches = expect_output(source, &
            '           7'//new_line('a')//'           9'//new_line('a'), &
            scratch_path('ffc_tbp_function_dispatch'))
    end function test_function_binding_dispatches

    logical function test_identity_survives_repassing_before_dispatch()
        ! The dynamic type reaches the dispatch site through two hand-offs, so
        ! dispatch consults the original value's identity, not the type of the
        ! nearest dummy.
        character(len=:), allocatable :: source

        source = hierarchy()// &
            '  subroutine outer(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    call inner(self)'//new_line('a')// &
            '  end subroutine outer'//new_line('a')// &
            '  subroutine inner(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    call self%speak()'//new_line('a')// &
            '  end subroutine inner'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(ext_t) :: e'//new_line('a')// &
            '  e%x = 2'//new_line('a')// &
            '  e%y = 3'//new_line('a')// &
            '  call outer(e)'//new_line('a')// &
            'end program main'

        test_identity_survives_repassing_before_dispatch = expect_output(source, &
            '         200'//new_line('a'), scratch_path('ffc_tbp_repassed_dispatch'))
    end function test_identity_survives_repassing_before_dispatch

    logical function test_monomorphic_receiver_stays_static()
        ! A type(t) receiver has no runtime identity: it keeps direct dispatch
        ! and still calls its own binding.
        character(len=:), allocatable :: source

        source = hierarchy()// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(ext_t) :: e'//new_line('a')// &
            '  e%x = 2'//new_line('a')// &
            '  e%y = 3'//new_line('a')// &
            '  call e%speak()'//new_line('a')// &
            '  call e%tag()'//new_line('a')// &
            'end program main'

        test_monomorphic_receiver_stays_static = expect_output(source, &
            '         200'//new_line('a')//'         300'//new_line('a'), &
            scratch_path('ffc_tbp_monomorphic'))
    end function test_monomorphic_receiver_stays_static

    logical function test_vtable_symbols_are_emitted()
        ! One vtable per type carrying bindings, plus the type anchor the
        ! dynamic identities are offsets from, are in the linked executable.
        character(len=:), allocatable :: source
        logical :: ok

        source = hierarchy()// &
            '  subroutine run(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    call self%speak()'//new_line('a')// &
            '  end subroutine run'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(ext_t) :: e'//new_line('a')// &
            '  e%x = 2'//new_line('a')// &
            '  e%y = 3'//new_line('a')// &
            '  call run(e)'//new_line('a')// &
            'end program main'

        ok = expect_exe_has_symbol(source, scratch_path('ffc_tbp_vtable_syms.o'), &
            '__ffc_vtable_h6d3a3a626173655f74')
        if (.not. expect_exe_has_symbol(source, scratch_path('ffc_tbp_vtable_syms2.o'), &
            '__ffc_vtable_h6d3a3a6578745f74')) ok = .false.
        if (.not. expect_exe_has_symbol(source, scratch_path('ffc_tbp_vtable_syms3.o'), &
            '__ffc_type_anchor')) ok = .false.
        test_vtable_symbols_are_emitted = ok
    end function test_vtable_symbols_are_emitted

    logical function test_same_named_bound_types_do_not_collide()
        ! The old vtable spelling collapsed module/type separators and
        ! source underscores. These legal identities intentionally exercise
        ! both dimensions while comparing the result with gfortran.
        character(len=:), allocatable :: source

        source = 'module a__b'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: t'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: value => a_value'//new_line('a')// &
            '  end type t'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function a_value(self)'//new_line('a')// &
            '    class(t), intent(in) :: self'//new_line('a')// &
            '    a_value = 7'//new_line('a')// &
            '  end function a_value'//new_line('a')// &
            'end module a__b'//new_line('a')// &
            'module a'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: b__t'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: value => b_value'//new_line('a')// &
            '  end type b__t'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function b_value(self)'//new_line('a')// &
            '    class(b__t), intent(in) :: self'//new_line('a')// &
            '    b_value = 8'//new_line('a')// &
            '  end function b_value'//new_line('a')// &
            'end module a'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use a__b, only: t'//new_line('a')// &
            '  use a, only: b__t'//new_line('a')// &
            '  type(t) :: x'//new_line('a')// &
            '  type(b__t) :: y'//new_line('a')// &
            '  print *, x%value() + y%value()'//new_line('a')// &
            'end program main'

        test_same_named_bound_types_do_not_collide = &
            expect_output_matches_gfortran(source, 'same_named_bound_vtables')
        if (.not. expect_exe_has_symbol(source, &
            scratch_path('ffc_same_named_identity_symbols.o'), &
            '__ffc_type_info_h615f5f623a3a74')) &
            test_same_named_bound_types_do_not_collide = .false.
        if (.not. expect_exe_has_symbol(source, &
            scratch_path('ffc_same_named_identity_symbols2.o'), &
            '__ffc_type_info_h613a3a625f5f74')) &
            test_same_named_bound_types_do_not_collide = .false.
        if (.not. expect_exe_has_symbol(source, &
            scratch_path('ffc_same_named_vtable_symbols.o'), &
            '__ffc_vtable_h615f5f623a3a74')) &
            test_same_named_bound_types_do_not_collide = .false.
        if (.not. expect_exe_has_symbol(source, &
            scratch_path('ffc_same_named_vtable_symbols2.o'), &
            '__ffc_vtable_h613a3a625f5f74')) &
            test_same_named_bound_types_do_not_collide = .false.
    end function test_same_named_bound_types_do_not_collide

    logical function test_underscore_escape_boundaries_do_not_collide()
        ! A trailing source underscore and a following source `u` must remain
        ! distinct in ABI names. Compare execution with gfortran and require
        ! both self-delimited type-info symbols to survive linking.
        character(len=:), allocatable :: source

        source = 'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: a_'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: value => value_a_'//new_line('a')// &
            '  end type a_'//new_line('a')// &
            '  type :: a_u'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: value => value_a_u'//new_line('a')// &
            '  end type a_u'//new_line('a')// &
            'contains'//new_line('a')// &
            '  integer function value_a_(self)'//new_line('a')// &
            '    class(a_), intent(in) :: self'//new_line('a')// &
            '    value_a_ = 7'//new_line('a')// &
            '  end function value_a_'//new_line('a')// &
            '  integer function value_a_u(self)'//new_line('a')// &
            '    class(a_u), intent(in) :: self'//new_line('a')// &
            '    value_a_u = 8'//new_line('a')// &
            '  end function value_a_u'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  type(a_) :: x'//new_line('a')// &
            '  type(a_u) :: y'//new_line('a')// &
            '  print *, x%value() + y%value()'//new_line('a')// &
            'end program main'

        test_underscore_escape_boundaries_do_not_collide = &
            expect_output_matches_gfortran(source, 'underscore_escape_boundaries')
        if (.not. expect_exe_has_symbol(source, &
            scratch_path('ffc_underscore_escape_info1.o'), &
            '__ffc_type_info_h6d3a3a615f')) &
            test_underscore_escape_boundaries_do_not_collide = .false.
        if (.not. expect_exe_has_symbol(source, &
            scratch_path('ffc_underscore_escape_info2.o'), &
            '__ffc_type_info_h6d3a3a615f75')) &
            test_underscore_escape_boundaries_do_not_collide = .false.
    end function test_underscore_escape_boundaries_do_not_collide

    logical function test_duplicate_binding_is_rejected()
        ! Two bindings of the same name in one type have no single slot
        ! occupant, so the vtable cannot be built and the program is rejected.
        character(len=:), allocatable :: source

        source = 'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type :: base_t'//new_line('a')// &
            '    integer :: x'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: speak => one_speak'//new_line('a')// &
            '    procedure :: speak => two_speak'//new_line('a')// &
            '  end type base_t'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine one_speak(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    print *, 1'//new_line('a')// &
            '  end subroutine one_speak'//new_line('a')// &
            '  subroutine two_speak(self)'//new_line('a')// &
            '    class(base_t), intent(in) :: self'//new_line('a')// &
            '    print *, 2'//new_line('a')// &
            '  end subroutine two_speak'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type(base_t) :: b'//new_line('a')// &
            '  b%x = 1'//new_line('a')// &
            '  call b%speak()'//new_line('a')// &
            'end program main'

        test_duplicate_binding_is_rejected = expect_error_contains(source, &
            'declares the type-bound procedure "speak" more than once', &
            scratch_path('ffc_tbp_duplicate_binding'))
    end function test_duplicate_binding_is_rejected

    logical function test_deferred_bindings_dispatch()
        ! Deferred function and subroutine bindings of an abstract type take the
        ! passed object and the result kind from their abstract interface.
        character(len=*), parameter :: source = &
            'module shapes'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  type, abstract :: shape'//new_line('a')// &
            '    integer :: id = 0'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure(area_i), deferred :: area'//new_line('a')// &
            '    procedure(scale_i), deferred :: scale'//new_line('a')// &
            '    procedure :: report'//new_line('a')// &
            '  end type shape'//new_line('a')// &
            '  abstract interface'//new_line('a')// &
            '    real function area_i(s)'//new_line('a')// &
            '      import :: shape'//new_line('a')// &
            '      class(shape), intent(in) :: s'//new_line('a')// &
            '    end function area_i'//new_line('a')// &
            '    subroutine scale_i(s, f)'//new_line('a')// &
            '      import :: shape'//new_line('a')// &
            '      class(shape), intent(inout) :: s'//new_line('a')// &
            '      real, intent(in) :: f'//new_line('a')// &
            '    end subroutine scale_i'//new_line('a')// &
            '  end interface'//new_line('a')// &
            '  type, extends(shape) :: square'//new_line('a')// &
            '    real :: a = 1.0'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: area => square_area'//new_line('a')// &
            '    procedure :: scale => square_scale'//new_line('a')// &
            '  end type square'//new_line('a')// &
            '  type, extends(shape) :: rect'//new_line('a')// &
            '    real :: w = 1.0, h = 1.0'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    procedure :: area => rect_area'//new_line('a')// &
            '    procedure :: scale => rect_scale'//new_line('a')// &
            '  end type rect'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine report(s)'//new_line('a')// &
            '    class(shape), intent(in) :: s'//new_line('a')// &
            '    print *, s%id, s%area()'//new_line('a')// &
            '  end subroutine report'//new_line('a')// &
            '  real function square_area(s)'//new_line('a')// &
            '    class(square), intent(in) :: s'//new_line('a')// &
            '    square_area = s%a * s%a'//new_line('a')// &
            '  end function square_area'//new_line('a')// &
            '  subroutine square_scale(s, f)'//new_line('a')// &
            '    class(square), intent(inout) :: s'//new_line('a')// &
            '    real, intent(in) :: f'//new_line('a')// &
            '    s%a = s%a * f'//new_line('a')// &
            '  end subroutine square_scale'//new_line('a')// &
            '  real function rect_area(s)'//new_line('a')// &
            '    class(rect), intent(in) :: s'//new_line('a')// &
            '    rect_area = s%w * s%h'//new_line('a')// &
            '  end function rect_area'//new_line('a')// &
            '  subroutine rect_scale(s, f)'//new_line('a')// &
            '    class(rect), intent(inout) :: s'//new_line('a')// &
            '    real, intent(in) :: f'//new_line('a')// &
            '    s%w = s%w * f'//new_line('a')// &
            '    s%h = s%h * f'//new_line('a')// &
            '  end subroutine rect_scale'//new_line('a')// &
            'end module shapes'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use shapes'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  class(shape), allocatable :: s'//new_line('a')// &
            '  type(square) :: q'//new_line('a')// &
            '  type(rect) :: r'//new_line('a')// &
            '  real :: total'//new_line('a')// &
            '  q%id = 1'//new_line('a')// &
            '  q%a = 3.0'//new_line('a')// &
            '  r%id = 2'//new_line('a')// &
            '  r%w = 2.0'//new_line('a')// &
            '  r%h = 5.0'//new_line('a')// &
            '  allocate(s, source=q)'//new_line('a')// &
            '  call s%scale(2.0)'//new_line('a')// &
            '  total = s%area()'//new_line('a')// &
            '  call s%report()'//new_line('a')// &
            '  deallocate(s)'//new_line('a')// &
            '  allocate(s, source=r)'//new_line('a')// &
            '  call s%scale(0.5)'//new_line('a')// &
            '  total = total + s%area()'//new_line('a')// &
            '  call s%report()'//new_line('a')// &
            '  print *, total, s%area() > 2.0'//new_line('a')// &
            'end program main'

        test_deferred_bindings_dispatch = &
            expect_output_matches_gfortran(source, 'deferred_bindings_dispatch')
    end function test_deferred_bindings_dispatch

end subroutine case_test_session_typebound_override_dispatch_compiler
