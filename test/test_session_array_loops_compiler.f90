! fo: dispatcher
module ffc_case_test_session_array_loops_compiler
    implicit none
    private
    public :: case_test_session_array_loops_compiler
    interface
        subroutine case_test_session_array_loops_compiler()
        end subroutine case_test_session_array_loops_compiler
    end interface
end module ffc_case_test_session_array_loops_compiler

subroutine case_test_session_array_loops_compiler()
    use ffc_test_support, only: compile_to_exe, expect_output_matches_gfortran, &
        scratch_path
    implicit none
    save

    logical :: passed

    passed = .true.
    if (.not. test_large_array_values()) passed = .false.
    if (.not. test_code_size_independent_of_extent()) passed = .false.
    if (.not. passed) stop 1
    print *, 'PASS: whole-array broadcasts, masks and comparisons emit loops'

contains

    logical function test_large_array_values()
        character(len=*), parameter :: source = &
            'program large_array_values'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    real :: a(20000), b(20000)'//new_line('a')// &
            '    integer :: k(5), i'//new_line('a')// &
            '    b = 1.0'//new_line('a')// &
            '    a = b + 2.0'//new_line('a')// &
            '    a(7) = -1.0'//new_line('a')// &
            '    print *, sum(a), any(a < 0.0), all(a > 0.0)'//new_line('a')// &
            '    print *, count(a + b > 3.5), count(a > 2.5)'//new_line('a')// &
            '    k = [1, 2, 3, 4, 5]'//new_line('a')// &
            '    i = 3'//new_line('a')// &
            '    print *, count(k > 2.5), i > 2.5, 2.5 < i, i == 3.0'// &
            new_line('a')// &
            'end program large_array_values'

        test_large_array_values = expect_output_matches_gfortran(source, &
            'array_loops_01')
    end function test_large_array_values

    logical function test_code_size_independent_of_extent()
        ! An element-by-element expansion of a 200000-element broadcast and
        ! mask would produce megabytes of code; a loop stays small.
        character(len=*), parameter :: source = &
            'program code_size'//new_line('a')// &
            '    implicit none'//new_line('a')// &
            '    real :: a(200000)'//new_line('a')// &
            '    a = 1.0'//new_line('a')// &
            '    print *, any(a > 2.0), count(a + a > 1.0)'//new_line('a')// &
            'end program code_size'
        character(len=:), allocatable :: exe, error_msg
        integer :: bytes

        test_code_size_independent_of_extent = .false.
        exe = scratch_path('ffc_array_loops_size')
        call compile_to_exe(source, exe, error_msg)
        if (len_trim(error_msg) > 0) then
            print *, 'FAIL[array_loops_02]: ', trim(error_msg)
            return
        end if
        inquire (file=exe, size=bytes)
        if (bytes <= 0 .or. bytes > 1000000) then
            print *, 'FAIL[array_loops_02]: executable has ', bytes, ' bytes'
            return
        end if
        test_code_size_independent_of_extent = .true.
    end function test_code_size_independent_of_extent

end subroutine case_test_session_array_loops_compiler
