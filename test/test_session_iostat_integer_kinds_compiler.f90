! fo: dispatcher
module ffc_case_test_session_iostat_integer_kinds_compiler
    implicit none
    private
    public :: case_test_session_iostat_integer_kinds_compiler
    interface
        subroutine case_test_session_iostat_integer_kinds_compiler()
        end subroutine case_test_session_iostat_integer_kinds_compiler
    end interface
end module ffc_case_test_session_iostat_integer_kinds_compiler

subroutine case_test_session_iostat_integer_kinds_compiler()
    ! IOSTAT= takes an integer variable of any kind (F2023 12.11.5): the
    ! status of a successful and of a failing READ, and of a failing OPEN.
    use ffc_test_support, only: expect_output_matches_gfortran
    implicit none
    save

    character(len=*), parameter :: nl = new_line('a')
    character(len=*), parameter :: source = &
        'program iostat_kinds'//nl// &
        '  implicit none'//nl// &
        '  character(len=8) :: good = ''42'', bad = ''x'''//nl// &
        '  integer :: i'//nl// &
        '  integer(kind=1) :: s1'//nl// &
        '  integer(kind=2) :: s2'//nl// &
        '  integer(kind=8) :: s8'//nl// &
        '  read (good, *, iostat=s1) i'//nl// &
        '  print *, i, s1'//nl// &
        '  read (bad, *, iostat=s2) i'//nl// &
        '  print *, s2 > 0'//nl// &
        '  open (unit=11, file=''/nonexistent/dir/f'', status=''old'', iostat=s8)'//nl// &
        '  print *, s8 > 0'//nl// &
        'end program iostat_kinds'

    if (.not. expect_output_matches_gfortran(source, 'iostat_integer_kinds')) &
        error stop 1
    print *, 'PASS: IOSTAT accepts integer variables of every kind'
end subroutine case_test_session_iostat_integer_kinds_compiler
