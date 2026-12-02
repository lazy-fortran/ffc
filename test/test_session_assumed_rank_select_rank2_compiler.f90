! fo: dispatcher
module ffc_case_test_session_assumed_rank_select_rank2_compiler
    implicit none
    private
    public :: case_test_session_assumed_rank_select_rank2_compiler
    interface
        subroutine case_test_session_assumed_rank_select_rank2_compiler()
        end subroutine case_test_session_assumed_rank_select_rank2_compiler
    end interface
end module ffc_case_test_session_assumed_rank_select_rank2_compiler

subroutine case_test_session_assumed_rank_select_rank2_compiler()
    use ffc_test_support, only: scratch_path, expect_output, expect_error_contains
    implicit none
    save

    character(len=*), parameter :: source = &
        'program main'//new_line('a')// &
        '  real :: a(2,3)'//new_line('a')// &
        '  a = reshape([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])'//new_line('a')// &
        '  call touch(a)'//new_line('a')// &
        'contains'//new_line('a')// &
        '  subroutine touch(x)'//new_line('a')// &
        '    real :: x(..)'//new_line('a')// &
        '    select rank (x)'//new_line('a')// &
        '    rank (2)'//new_line('a')// &
        '      x(2,1) = x(2,1) + 10.0'//new_line('a')// &
        '      x(1,2) = x(1,2) + 20.0'//new_line('a')// &
        '      print *, nint(x(1,1)), nint(x(2,1)), nint(x(1,2)), nint(x(2,2)), nint(x(1,3)), nint(x(2,3))'//new_line('a')// &
        '    end select'//new_line('a')// &
        '  end subroutine touch'//new_line('a')// &
        'end program main'

    character(len=*), parameter :: expected = &
        '           1          12          23           4           5           6'//new_line('a')

    print *, '=== direct session assumed-rank rank-2 SELECT RANK test ==='
    if (.not. expect_output(source, expected, &
            scratch_path('ffc_session_assumed_rank_select_rank2'))) then
        print *, 'FAIL: ffc rank-2 behavioral case'
        stop 1
    end if
    if (.not. test_gfortran_oracle()) then
        print *, 'FAIL: independent gfortran behavioral oracle'
        stop 1
    end if
    if (.not. test_refusals()) then
        print *, 'FAIL: rank-2 refusal cases'
        stop 1
    end if
    print *, 'PASS: rank-2 REAL assumed-rank descriptor arm uses column-major access'

contains

    logical function test_gfortran_oracle()
        character(len=:), allocatable :: src_path
        character(len=:), allocatable :: exe_path
        character(len=:), allocatable :: out_path
        character(len=:), allocatable :: actual
        integer :: unit, cmd_stat, exit_stat

        src_path = scratch_path('ffc_assumed_rank_select_rank2_oracle.f90')
        exe_path = scratch_path('ffc_assumed_rank_select_rank2_oracle')
        out_path = scratch_path('ffc_assumed_rank_select_rank2_oracle.out')

        test_gfortran_oracle = .false.
        open (newunit=unit, file=src_path, status='replace', action='write')
        write (unit, '(a)') source
        close (unit)
        call execute_command_line('gfortran -ffree-line-length-none -std=f2018 '//src_path//' -o '//exe_path, &
            exitstat=exit_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0 .or. exit_stat /= 0) return
        call execute_command_line(exe_path//' | tr -s " " > '//out_path, &
            exitstat=exit_stat, cmdstat=cmd_stat)
        if (cmd_stat /= 0 .or. exit_stat /= 0) return
        call read_text(out_path, actual)
        call execute_command_line('rm -f '//src_path//' '//exe_path//' '//out_path)
        if (.not. allocated(actual)) return
        test_gfortran_oracle = index(actual, '1 12 23 4 5 6') == 1
    end function test_gfortran_oracle

    logical function test_refusals()
        character(len=*), parameter :: rank_default = &
            'program main'//new_line('a')// &
            '  real :: a(2,2,2)'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (2)'//new_line('a')// &
            '      print *, 2'//new_line('a')// &
            '    rank default'//new_line('a')// &
            '      print *, -1'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: rank_star = &
            'program main'//new_line('a')// &
            '  real :: a(2,2)'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (*)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: rank_one = &
            'program main'//new_line('a')// &
            '  real :: a(2,2,2)'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (1)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'

        test_refusals = .true.
        if (.not. expect_output(rank_default, '          -1'//new_line('a'), &
                scratch_path('ffc_assumed_rank_rank2_default_pass'))) test_refusals = .false.
        if (.not. expect_error_contains(rank_star, 'RANK (*) is refused', &
                scratch_path('ffc_assumed_rank_rank2_star_reject'))) test_refusals = .false.
        if (.not. expect_output(rank_one, '', &
                scratch_path('ffc_assumed_rank_rank2_actual_noop'))) test_refusals = .false.
    end function test_refusals

    subroutine read_text(path, text)
        character(len=*), intent(in) :: path
        character(len=:), allocatable, intent(out) :: text
        character(len=256) :: line
        integer :: unit, stat

        allocate (character(len=0) :: text)
        open (newunit=unit, file=path, status='old', action='read', iostat=stat)
        if (stat /= 0) then
            deallocate (text)
            return
        end if
        do
            read (unit, '(a)', iostat=stat) line
            if (stat /= 0) exit
            text = text//adjustl(trim(line))//new_line('a')
        end do
        close (unit)
    end subroutine read_text

end subroutine case_test_session_assumed_rank_select_rank2_compiler
