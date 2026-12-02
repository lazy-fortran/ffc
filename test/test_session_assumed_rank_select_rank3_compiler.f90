! fo: dispatcher
module ffc_case_test_session_assumed_rank_select_rank3_compiler
    implicit none
    private
    public :: case_test_session_assumed_rank_select_rank3_compiler
    interface
        subroutine case_test_session_assumed_rank_select_rank3_compiler()
        end subroutine case_test_session_assumed_rank_select_rank3_compiler
    end interface
end module ffc_case_test_session_assumed_rank_select_rank3_compiler

subroutine case_test_session_assumed_rank_select_rank3_compiler()
    use ffc_test_support, only: scratch_path, expect_output, expect_error_contains
    implicit none
    save

    character(len=*), parameter :: source = &
        'program main'//new_line('a')// &
        '  real :: a(2,3,2)'//new_line('a')// &
        '  a = 0.0'//new_line('a')// &
        '  a(1,1,1) = 1.0'//new_line('a')// &
        '  a(2,1,1) = 2.0'//new_line('a')// &
        '  a(1,2,1) = 3.0'//new_line('a')// &
        '  a(2,2,1) = 4.0'//new_line('a')// &
        '  a(1,3,1) = 5.0'//new_line('a')// &
        '  a(2,3,1) = 6.0'//new_line('a')// &
        '  a(1,1,2) = 7.0'//new_line('a')// &
        '  a(2,1,2) = 8.0'//new_line('a')// &
        '  a(1,2,2) = 9.0'//new_line('a')// &
        '  a(2,2,2) = 10.0'//new_line('a')// &
        '  a(1,3,2) = 11.0'//new_line('a')// &
        '  a(2,3,2) = 12.0'//new_line('a')// &
        '  call touch(a)'//new_line('a')// &
        'contains'//new_line('a')// &
        '  subroutine touch(x)'//new_line('a')// &
        '    real :: x(..)'//new_line('a')// &
        '    select rank (x)'//new_line('a')// &
        '    rank (3)'//new_line('a')// &
        '      x(2,1,1) = x(2,1,1) + 10.0'//new_line('a')// &
        '      x(1,2,1) = x(1,2,1) + 20.0'//new_line('a')// &
        '      x(2,3,2) = x(2,3,2) + 30.0'//new_line('a')// &
        '      print *, nint(x(1,1,1)), nint(x(2,1,1)), '// &
        'nint(x(1,2,1)), nint(x(2,3,2))'//new_line('a')// &
        '    end select'//new_line('a')// &
        '  end subroutine touch'//new_line('a')// &
        'end program main'

    character(len=*), parameter :: expected = &
        '           1          12          23          42'//new_line('a')

    print *, '=== direct session assumed-rank rank-3 SELECT RANK test ==='
    if (.not. expect_output(source, expected, &
            scratch_path('ffc_session_assumed_rank_select_rank3'))) then
        print *, 'FAIL: ffc rank-3 behavioral case'
        stop 1
    end if
    if (.not. test_gfortran_oracle()) then
        print *, 'FAIL: independent gfortran differential oracle'
        stop 1
    end if
    if (.not. test_refusals()) then
        print *, 'FAIL: rank-3 refusal cases'
        stop 1
    end if
    print *, 'PASS: rank-3 REAL assumed-rank descriptor arm uses column-major access'

contains

    logical function test_gfortran_oracle()
        character(len=:), allocatable :: src_path
        character(len=:), allocatable :: exe_path
        character(len=:), allocatable :: out_path
        character(len=:), allocatable :: actual
        integer :: unit, cmd_stat, exit_stat

        src_path = scratch_path('ffc_assumed_rank_select_rank3_oracle.f90')
        exe_path = scratch_path('ffc_assumed_rank_select_rank3_oracle')
        out_path = scratch_path('ffc_assumed_rank_select_rank3_oracle.out')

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
        test_gfortran_oracle = index(actual, '1 12 23 42') == 1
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
            '    rank (3)'//new_line('a')// &
            '      print *, 3'//new_line('a')// &
            '    rank default'//new_line('a')// &
            '      print *, -1'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: rank_star = &
            'program main'//new_line('a')// &
            '  real :: a(2,2,2)'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (*)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: scalar_actual = &
            'program main'//new_line('a')// &
            '  real :: a'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (3)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: dynamic_shape = &
            'program main'//new_line('a')// &
            '  call driver(2)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine driver(n)'//new_line('a')// &
            '    integer :: n'//new_line('a')// &
            '    real :: a(n,2)'//new_line('a')// &
            '    call work(a)'//new_line('a')// &
            '  end subroutine driver'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (2)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: pointer_actual = &
            'program main'//new_line('a')// &
            '  real, target :: a(2,2)'//new_line('a')// &
            '  real, pointer :: p(:,:)'//new_line('a')// &
            '  p => a'//new_line('a')// &
            '  call work(p)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (2)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: allocatable_actual = &
            'program main'//new_line('a')// &
            '  real, allocatable :: a(:,:)'//new_line('a')// &
            '  allocate(a(2,2))'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (2)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: section_actual = &
            'program main'//new_line('a')// &
            '  real :: a(2,2)'//new_line('a')// &
            '  call work(a(:,1))'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (1)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: integer_actual = &
            'program main'//new_line('a')// &
            '  integer :: a(2,2,2)'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (3)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: global_actual = &
            'module state'//new_line('a')// &
            '  real :: a(2)'//new_line('a')// &
            'end module state'//new_line('a')// &
            'program main'//new_line('a')// &
            '  use state'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (1)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: multiple_arms = &
            'program main'//new_line('a')// &
            '  real :: a(2,2,2)'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (3)'//new_line('a')// &
            '    rank (2)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: missing_arm = &
            'program main'//new_line('a')// &
            '  real :: a(2,2,2)'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'
        character(len=*), parameter :: rank_five = &
            'program main'//new_line('a')// &
            '  real :: a(2,2,2,2,2)'//new_line('a')// &
            '  call work(a)'//new_line('a')// &
            'contains'//new_line('a')// &
            '  subroutine work(x)'//new_line('a')// &
            '    real :: x(..)'//new_line('a')// &
            '    select rank (x)'//new_line('a')// &
            '    rank (3)'//new_line('a')// &
            '    end select'//new_line('a')// &
            '  end subroutine work'//new_line('a')// &
            'end program main'

        test_refusals = .true.
        if (.not. expect_output(rank_default, '           3'//new_line('a'), &
                scratch_path('ffc_assumed_rank_rank3_default_pass'))) test_refusals = .false.
        if (.not. expect_error_contains(rank_star, 'RANK (*) is refused', &
                scratch_path('ffc_assumed_rank_rank3_star_reject'))) test_refusals = .false.
        if (.not. expect_error_contains(scalar_actual, 'only a whole array is supported', &
                scratch_path('ffc_assumed_rank_rank3_scalar_reject'))) test_refusals = .false.
        if (.not. expect_error_contains(dynamic_shape, 'dynamic shapes are not supported', &
                scratch_path('ffc_assumed_rank_rank3_dynamic_reject'))) test_refusals = .false.
        if (.not. expect_error_contains(pointer_actual, 'pointer and alias actuals are refused', &
                scratch_path('ffc_assumed_rank_rank3_pointer_reject'))) test_refusals = .false.
        if (.not. expect_error_contains(allocatable_actual, 'only a whole array is supported', &
                scratch_path('ffc_assumed_rank_rank3_allocatable_reject'))) test_refusals = .false.
        if (.not. expect_error_contains(section_actual, 'only a whole array is supported', &
                scratch_path('ffc_assumed_rank_rank3_section_reject'))) test_refusals = .false.
        if (.not. expect_error_contains(integer_actual, 'only REAL whole arrays are supported', &
                scratch_path('ffc_assumed_rank_rank3_kind_reject'))) test_refusals = .false.
        if (.not. expect_error_contains(global_actual, 'global storage is refused', &
                scratch_path('ffc_assumed_rank_rank3_global_reject'))) test_refusals = .false.
        if (.not. expect_output(multiple_arms, '', &
                scratch_path('ffc_assumed_rank_rank3_multiple_noop'))) test_refusals = .false.
        if (.not. expect_output(missing_arm, '', &
                scratch_path('ffc_assumed_rank_rank3_missing_noop'))) test_refusals = .false.
        if (.not. expect_error_contains(rank_five, &
                'only a rank-1, rank-2, rank-3, or rank-4 whole REAL array', &
                scratch_path('ffc_assumed_rank_rank3_rank5_reject'))) test_refusals = .false.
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

end subroutine case_test_session_assumed_rank_select_rank3_compiler
