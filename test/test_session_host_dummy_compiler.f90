! fo: dispatcher
module ffc_case_test_session_host_dummy_compiler
    implicit none
    private
    public :: case_test_session_host_dummy_compiler
    interface
        subroutine case_test_session_host_dummy_compiler()
        end subroutine case_test_session_host_dummy_compiler
    end interface
end module ffc_case_test_session_host_dummy_compiler

subroutine case_test_session_host_dummy_compiler()
    !! An internal procedure reads and defines the dummy arguments of its
    !! host by host association (F2023 19.5.1.4), so it sees the actual
    !! argument and the caller sees its updates.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    logical :: all_passed

    print *, '=== direct session host dummy association compiler test ==='

    all_passed = .true.
    if (.not. test_external_host_dummies()) all_passed = .false.
    if (.not. test_module_host_dummy()) all_passed = .false.
    if (.not. test_default_real_host_dummy()) all_passed = .false.

    if (.not. all_passed) stop 1
    print *, 'PASS: internal procedures associate host dummies'

contains

    logical function test_external_host_dummies()
        character(len=*), parameter :: source = &
            'subroutine outer(n, x, flag)'//new_line('a')// &
            '  integer, intent(in) :: n'//new_line('a')// &
            '  double precision, intent(inout) :: x'//new_line('a')// &
            '  logical, intent(out) :: flag'//new_line('a')// &
            '  call add()'//new_line('a')// &
            '  print *, n, x, get()'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine add()'//new_line('a')// &
            '    x = x + n'//new_line('a')// &
            '    flag = x > 4d0'//new_line('a')// &
            '  end subroutine add'//new_line('a')// &
            '  integer function get()'//new_line('a')// &
            '    get = n * 10'//new_line('a')// &
            '  end function get'//new_line('a')// &
            'end subroutine outer'//new_line('a')// &
            'program main'//new_line('a')// &
            '  double precision :: y'//new_line('a')// &
            '  logical :: big'//new_line('a')// &
            '  y = 1.5d0'//new_line('a')// &
            '  call outer(3, y, big)'//new_line('a')// &
            '  print *, y, big'//new_line('a')// &
            '  call outer(-2, y, big)'//new_line('a')// &
            '  print *, y, big'//new_line('a')// &
            'end program main'

        test_external_host_dummies = expect_output_matches_gfortran(source, &
            'ffc_session_host_dummy_external')
    end function test_external_host_dummies

    logical function test_module_host_dummy()
        character(len=*), parameter :: source = &
            'module hm'//new_line('a')// &
            '  implicit none'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine outer(n)'//new_line('a')// &
            '    integer, intent(in) :: n'//new_line('a')// &
            '    integer :: total'//new_line('a')// &
            '    total = 0'//new_line('a')// &
            '    call add(n)'//new_line('a')// &
            '    call add(2*n)'//new_line('a')// &
            '    print *, total, twice()'//new_line('a')// &
            '  contains'//new_line('a')// &
            '    subroutine add(k)'//new_line('a')// &
            '      integer, intent(in) :: k'//new_line('a')// &
            '      total = total + k'//new_line('a')// &
            '    end subroutine add'//new_line('a')// &
            '    integer function twice()'//new_line('a')// &
            '      twice = 2*total + n'//new_line('a')// &
            '    end function twice'//new_line('a')// &
            '  end subroutine outer'//new_line('a')// &
            'end module hm'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use hm'//new_line('a')// &
            '  call outer(5)'//new_line('a')// &
            '  call outer(7)'//new_line('a')// &
            'end program main'

        test_module_host_dummy = expect_output_matches_gfortran(source, &
            'ffc_session_host_dummy_module')
    end function test_module_host_dummy

    logical function test_default_real_host_dummy()
        ! Default REAL storage is four bytes. Accessing the dummy as real(8)
        ! would read garbage and clobber the caller's neighbouring storage.
        character(len=*), parameter :: source = &
            'subroutine outer(x, n)'//new_line('a')// &
            '  real, intent(inout) :: x'//new_line('a')// &
            '  integer, intent(in) :: n'//new_line('a')// &
            '  call add()'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine add()'//new_line('a')// &
            '    print *, x'//new_line('a')// &
            '    x = x + n'//new_line('a')// &
            '  end subroutine add'//new_line('a')// &
            'end subroutine outer'//new_line('a')// &
            'program main'//new_line('a')// &
            '  real :: y(2)'//new_line('a')// &
            '  y = [1.5, 7.25]'//new_line('a')// &
            '  call outer(y(1), 3)'//new_line('a')// &
            '  print *, y'//new_line('a')// &
            'end program main'

        test_default_real_host_dummy = expect_output_matches_gfortran(source, &
            'ffc_session_host_dummy_real')
    end function test_default_real_host_dummy

end subroutine case_test_session_host_dummy_compiler
