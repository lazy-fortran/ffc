! fo: dispatcher
module ffc_case_test_session_module_visibility_compiler
    implicit none
    private
    public :: case_test_session_module_visibility_compiler
    interface
        subroutine case_test_session_module_visibility_compiler()
        end subroutine case_test_session_module_visibility_compiler
    end interface
end module ffc_case_test_session_module_visibility_compiler

subroutine case_test_session_module_visibility_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_error_contains, &
        expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== module visibility (public/private) compiler test ==='

    all_passed = .true.
    if (.not. test_private_constant_not_visible_outside_module()) &
        all_passed = .false.
    if (.not. test_public_constant_visible_through_default_private_module()) &
        all_passed = .false.
    if (.not. test_attribute_form_private_on_decl()) all_passed = .false.
    if (.not. test_private_state_used_by_module_procedures()) &
        all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: module visibility honored'

contains

    logical function test_private_constant_not_visible_outside_module()
        ! private :: HIDDEN keeps HIDDEN out of the caller's scope.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  private :: hidden'//new_line('a')// &
            '  integer, parameter :: hidden = 7'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  stop hidden'//new_line('a')// &
            'end program main'

        test_private_constant_not_visible_outside_module = &
            expect_error_contains(source, 'hidden', &
            scratch_path('ffc_session_vis_private_list_test'))
    end function test_private_constant_not_visible_outside_module

    logical function test_public_constant_visible_through_default_private_module()
        ! A bare `private` flips the default; `public :: visible` re-exports it.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  private'//new_line('a')// &
            '  integer, parameter :: hidden = 7'//new_line('a')// &
            '  public :: visible'//new_line('a')// &
            '  integer, parameter :: visible = 9'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  stop visible'//new_line('a')// &
            'end program main'

        test_public_constant_visible_through_default_private_module = &
            expect_exit_status(source, 9, scratch_path('ffc_session_vis_default_test'))
    end function test_public_constant_visible_through_default_private_module

    logical function test_attribute_form_private_on_decl()
        ! integer, private, parameter :: HIDDEN is not exported.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer, private, parameter :: hidden = 7'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  stop hidden'//new_line('a')// &
            'end program main'

        test_attribute_form_private_on_decl = &
            expect_error_contains(source, 'hidden', &
            scratch_path('ffc_session_vis_attr_test'))
    end function test_attribute_form_private_on_decl

    logical function test_private_state_used_by_module_procedures()
        ! PRIVATE module variables and constants stay hidden from the using
        ! program, which declares its own COUNTER and STEP, but the module's
        ! own procedures read and update them.
        character(len=*), parameter :: source = &
            'module m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  private'//new_line('a')// &
            '  integer :: counter = 0'//new_line('a')// &
            '  integer, parameter :: step = 3'//new_line('a')// &
            '  real, private :: total = 0.5'//new_line('a')// &
            '  public :: bump, get'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine bump(by)'//new_line('a')// &
            '    integer, intent(in), optional :: by'//new_line('a')// &
            '    if (present(by)) then'//new_line('a')// &
            '      counter = counter + by'//new_line('a')// &
            '    else'//new_line('a')// &
            '      counter = counter + step'//new_line('a')// &
            '    end if'//new_line('a')// &
            '    total = total + 1.0'//new_line('a')// &
            '  end subroutine bump'//new_line('a')// &
            '  integer function get()'//new_line('a')// &
            '    get = counter + int(total)'//new_line('a')// &
            '  end function get'//new_line('a')// &
            'end module m'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use m'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  integer :: counter = 40, step = 2'//new_line('a')// &
            '  call bump()'//new_line('a')// &
            '  call bump(5)'//new_line('a')// &
            '  print *, get(), counter, step'//new_line('a')// &
            'end program main'

        test_private_state_used_by_module_procedures = &
            expect_output_matches_gfortran(source, &
            'ffc_session_vis_private_state')
    end function test_private_state_used_by_module_procedures

end subroutine case_test_session_module_visibility_compiler
