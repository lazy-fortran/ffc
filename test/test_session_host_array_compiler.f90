! fo: dispatcher
module ffc_case_test_session_host_array_compiler
    implicit none
    private
    public :: case_test_session_host_array_compiler
    interface
        subroutine case_test_session_host_array_compiler()
        end subroutine case_test_session_host_array_compiler
    end interface
end module ffc_case_test_session_host_array_compiler

subroutine case_test_session_host_array_compiler()
    !! Internal procedures share their host's fixed-size arrays, whether they
    !! reference the whole array or only its elements, and see the host's
    !! initial values.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session host array association compiler test ==='

    all_passed = .true.
    if (.not. test_program_host_arrays()) all_passed = .false.
    if (.not. test_procedure_host_array()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: internal procedures share host arrays'

contains

    logical function test_program_host_arrays()
        character(len=*), parameter :: source = &
            'program main'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            '  real :: x(4) = [1., 2., 3., 4.]'//new_line('a')// &
            '  integer :: k(3)'//new_line('a')// &
            '  k = [5, 6, 7]'//new_line('a')// &
            '  call twice()'//new_line('a')// &
            '  print *, x, k, norm()'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine twice()'//new_line('a')// &
            '    integer :: i'//new_line('a')// &
            '    do i = 1, 3'//new_line('a')// &
            '      x(i) = x(i) * 2'//new_line('a')// &
            '      k(i) = k(i) + i'//new_line('a')// &
            '    end do'//new_line('a')// &
            '  end subroutine twice'//new_line('a')// &
            '  real function norm()'//new_line('a')// &
            '    norm = sqrt(sum(x*x))'//new_line('a')// &
            '  end function norm'//new_line('a')// &
            'end program main'

        test_program_host_arrays = expect_output_matches_gfortran(source, &
            'ffc_session_host_array_program')
    end function test_program_host_arrays

    logical function test_procedure_host_array()
        character(len=*), parameter :: source = &
            'module mm'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine outer(base)'//new_line('a')// &
            '    integer, intent(in) :: base'//new_line('a')// &
            '    integer :: a(3)'//new_line('a')// &
            '    a = [1, 2, 3] + base'//new_line('a')// &
            '    call bump()'//new_line('a')// &
            '    print *, a'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    subroutine bump()'//new_line('a')// &
            '      a(2) = a(2) + 10'//new_line('a')// &
            '      print *, sum(a)'//new_line('a')// &
            '    end subroutine bump'//new_line('a')// &
            '  end subroutine outer'//new_line('a')// &
            'end module mm'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use mm'//new_line('a')// &
            '  call outer(0)'//new_line('a')// &
            '  call outer(100)'//new_line('a')// &
            'end program main'

        test_procedure_host_array = expect_output_matches_gfortran(source, &
            'ffc_session_host_array_procedure')
    end function test_procedure_host_array

end subroutine case_test_session_host_array_compiler
