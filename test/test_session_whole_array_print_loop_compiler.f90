! fo: dispatcher
module ffc_case_test_session_whole_array_print_loop_compiler
    implicit none
    private
    public :: case_test_session_whole_array_print_loop_compiler
    interface
        subroutine case_test_session_whole_array_print_loop_compiler()
        end subroutine case_test_session_whole_array_print_loop_compiler
    end interface
end module ffc_case_test_session_whole_array_print_loop_compiler

subroutine case_test_session_whole_array_print_loop_compiler()
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    ! Unrolled, the three 20000-element prints took 78 s to compile.
    character(len=*), parameter :: source = &
        'program main'//new_line('a')// &
        '  integer :: a(20000), i'//new_line('a')// &
        '  real :: r(20000)'//new_line('a')// &
        '  integer(1) :: b1(-1:1)'//new_line('a')// &
        '  integer(2) :: b2(3)'//new_line('a')// &
        '  integer(8) :: b8(3)'//new_line('a')// &
        '  logical :: l(2, 2)'//new_line('a')// &
        '  do i = 1, 20000'//new_line('a')// &
        '    a(i) = i'//new_line('a')// &
        '    r(i) = real(i) / 4.0'//new_line('a')// &
        '  end do'//new_line('a')// &
        '  b1 = [1_1, -2_1, 3_1]'//new_line('a')// &
        '  b2 = [100_2, -200_2, 300_2]'//new_line('a')// &
        '  b8 = [huge(1_8), -5_8, 6_8]'//new_line('a')// &
        '  l = reshape([.true., .false., .false., .true.], [2, 2])'// &
        new_line('a')// &
        '  print *, a'//new_line('a')// &
        '  print *, r'//new_line('a')// &
        '  print *, a + 1'//new_line('a')// &
        '  print *, b1'//new_line('a')// &
        '  print *, b2'//new_line('a')// &
        '  print *, b8'//new_line('a')// &
        '  print *, l, .not. l'//new_line('a')// &
        'end program main'

    if (.not. expect_output_matches_gfortran(source, 'whole_array_print_loop')) &
        stop 1
    print *, 'PASS: whole-array prints of any extent match gfortran'
end subroutine case_test_session_whole_array_print_loop_compiler
