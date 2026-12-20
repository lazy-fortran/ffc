! fo: dispatcher
module ffc_case_test_session_safety_summaries_compiler
    implicit none
    private
    public :: case_test_session_safety_summaries_compiler
    interface
        subroutine case_test_session_safety_summaries_compiler()
        end subroutine case_test_session_safety_summaries_compiler
    end interface
end module ffc_case_test_session_safety_summaries_compiler

subroutine case_test_session_safety_summaries_compiler()
    ! ffc --safety checks a unit against <module>.fsum summaries of the modules
    ! it uses and writes the summary of each module it defines beside its .fmod,
    ! so a program compiled separately sees allocations made in other units.
    use ffc_test_support, only: scratch_path
    implicit none
    save

    character(len=1), parameter :: nl = new_line('a')
    character(len=:), allocatable :: dir, ffc, report
    integer :: status

    dir = scratch_path('ffc_safety_summaries')
    call execute_command_line('rm -rf '//dir//' && mkdir -p '//dir)
    ffc = "exe=$(ls -t build/*/app/ffc build/fo/bin/ffc 2>/dev/null | head -n 1); "// &
        'test -n "$exe" && "$exe"'
    call write_file(dir//'/fields.f90', &
        'module fields'//nl// &
        '    implicit none'//nl// &
        '    real, allocatable :: m_e(:)'//nl// &
        'contains'//nl// &
        '    subroutine alloc_fields(n)'//nl// &
        '        integer, intent(in) :: n'//nl// &
        '        allocate (m_e(n))'//nl// &
        '    end subroutine alloc_fields'//nl// &
        '    subroutine update(ideal)'//nl// &
        '        logical, intent(in) :: ideal'//nl// &
        '        if (.not. ideal) call alloc_fields(8)'//nl// &
        '        m_e = 0.0'//nl// &
        '    end subroutine update'//nl// &
        'end module fields'//nl)
    call write_file(dir//'/main.f90', &
        'program main'//nl// &
        '    use fields, only: update'//nl// &
        '    implicit none'//nl// &
        '    call update(.true.)'//nl// &
        'end program main'//nl)

    call execute_command_line("sh -c '"//ffc//' '//dir//'/fields.f90 -c -o '//dir// &
        '/fields.o --safety'//"'", exitstat=status)
    if (status /= 0) call fail('module unit does not compile with --safety')
    if (.not. file_has(dir//'/fields.fsum', 'requires fields::m_e state=AE')) &
        call fail('fields.fsum lacks the requirement of update')
    call execute_command_line("sh -c '"//ffc//' '//dir//'/main.f90 -o '//dir// &
        '/main -I '//dir//' '//dir//'/fields.o --safety 2> '//dir//"/main.err'", &
        exitstat=status)
    report = read_file(dir//'/main.err')
    if (index(report, '[802 allocation] m_e may not be allocated when update') == 0) &
        call fail('program does not see the summary: '//report)
    print *, 'PASS: safety summaries across separate compilation'

contains

    subroutine write_file(path, text)
        character(len=*), intent(in) :: path, text
        integer :: unit

        open (newunit=unit, file=path, status='replace', access='stream', &
            form='unformatted', action='write')
        write (unit) text
        close (unit)
    end subroutine write_file

    function read_file(path) result(text)
        character(len=*), intent(in) :: path
        character(len=:), allocatable :: text
        integer :: unit, bytes, ios

        text = ''
        open (newunit=unit, file=path, status='old', access='stream', &
            form='unformatted', action='read', iostat=ios)
        if (ios /= 0) return
        inquire (unit=unit, size=bytes)
        deallocate (text)
        allocate (character(len=max(bytes, 0)) :: text)
        if (bytes > 0) read (unit, iostat=ios) text
        close (unit)
    end function read_file

    logical function file_has(path, fragment)
        character(len=*), intent(in) :: path, fragment

        file_has = index(read_file(path), fragment) > 0
    end function file_has

    subroutine fail(message)
        character(len=*), intent(in) :: message

        print *, 'FAIL: '//message
        stop 1
    end subroutine fail

end subroutine case_test_session_safety_summaries_compiler
