! fo: dispatcher
module ffc_case_test_session_dotted_operators_compiler
    implicit none
    private
    public :: case_test_session_dotted_operators_compiler
    interface
        subroutine case_test_session_dotted_operators_compiler()
        end subroutine case_test_session_dotted_operators_compiler
    end interface
end module ffc_case_test_session_dotted_operators_compiler

subroutine case_test_session_dotted_operators_compiler()
    use ffc_test_support, only: scratch_path, expect_exit_status, expect_output
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session dotted comparison operator test ==='

    all_passed = .true.
    if (.not. test_integer_dotted()) all_passed = .false.
    if (.not. test_integer_dotted_uppercase()) all_passed = .false.
    if (.not. test_real_dotted()) all_passed = .false.
    if (.not. test_print_dotted_and_not()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: .eq./.ne./.lt./.gt./.le./.ge. lower like symbolic operators'

contains

    logical function test_print_dotted_and_not()
        ! Dotted relations after integer literals and .NOT. print as logicals.
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  logical :: l = .false.'//new_line('a')// &
            '  print *, 1.lt.2, 3.ge.4, .not. 1.ne.1'//new_line('a')// &
            '  print *, .NOT. l'//new_line('a')// &
            'end program main'

        test_print_dotted_and_not = expect_output(source, &
            ' T F T'//new_line('a')//' T'//new_line('a'), &
            scratch_path('ffc_session_dotted_print_test'))
    end function test_print_dotted_and_not

    logical function test_integer_dotted()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a = 3, b = 5'//new_line('a')// &
            '  if (a .ne. b .and. a .lt. b) stop 7'//new_line('a')// &
            '  stop 1'//new_line('a')// &
            'end program main'

        test_integer_dotted = expect_exit_status( &
            source, 7, scratch_path('ffc_session_dotted_int_test'))
    end function test_integer_dotted

    logical function test_integer_dotted_uppercase()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  integer :: a = 4'//new_line('a')// &
            '  if (a .EQ. 4 .and. a .GE. 4 .and. a .LE. 4) stop 9'//new_line('a')// &
            '  stop 1'//new_line('a')// &
            'end program main'

        test_integer_dotted_uppercase = expect_exit_status( &
            source, 9, scratch_path('ffc_session_dotted_upper_test'))
    end function test_integer_dotted_uppercase

    logical function test_real_dotted()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  real :: x = 1.5, y = 2.5'//new_line('a')// &
            '  if (x .lt. y .and. y .gt. x) stop 5'//new_line('a')// &
            '  stop 1'//new_line('a')// &
            'end program main'

        test_real_dotted = expect_exit_status( &
            source, 5, scratch_path('ffc_session_dotted_real_test'))
    end function test_real_dotted
end subroutine case_test_session_dotted_operators_compiler
