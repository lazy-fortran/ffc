! All mistakes of a file. The front end ends at the first one, so it starts again without what it has rejected, until it finds nothing else.
! It is the one that translates, so the rules and options are the same, and its first mistake comes first.
module mistake_list
  use driver_files, only: text, read_file, write_file
  use driver_system, only: start
  implicit none
  private
  public :: list_mistakes

  integer, parameter :: gap_statement = 1, gap_declaration = 2, gap_values = 3, gap_name = 4, gap_checked = 5       ! as in fortran_tokens
  integer, parameter :: most_shown = 25, most_gaps = 100, most_misplaced = 5
  character(len=*), parameter :: language = '!$fo language(', end_of_line = new_line('a')
  character(len=*), parameter :: stopped = 'STOP 1'//end_of_line            ! written before or behind the message

contains

  subroutine list_mistakes(command, input, folder, own, list)          ! input: file for the front end. list: empty if it finds none
    type(text), intent(in) :: command(:)
    character(len=*), intent(in) :: input, folder
    character(len=*), intent(in) :: own              ! the message of the first run
    character(len=:), allocatable, intent(out) :: list
    character(len=:), allocatable :: content, message
    integer :: gap(2, most_gaps), gaps, shown, misplaced, status, statement, place, may_declare, break, state
    character(len=1) :: kind
    logical :: is_there, is_syntax, is_broken
    list = ''
    call read_file(input, content, is_there)
    if (.not. is_there) return
    gaps = 0
    shown = 0
    misplaced = 0
    is_syntax = .true.                               ! the statements have never fitted together
    is_broken = .false.
    do while (gaps < most_gaps .and. shown < most_shown)
      call write_file(folder//'/listed', with_gaps(content, gap(:, :gaps)))
      call start(command, status, input=folder//'/listed', output=folder//'/nothing', messages=folder//'/listed_message')
      if (status == 0) return
      call read_file(folder//'/listed_message', message, is_there)
      if (index(message, stopped) == 1) message = message(len(stopped) + 1:)
      break = index(message, end_of_line)
      if (break == 0) return
      read (message(:break - 1), *, iostat=state) kind, statement, place, may_declare
      if (state /= 0) return                         ! it has no place in the program
      message = message(break + 1:)
      message = message(:index(message//end_of_line, end_of_line) - 1)
      if (gaps == 0 .and. message /= own) return     ! found after the meaning
      if (kind /= 's' .and. kind /= 'm') is_syntax = .false.
      if (kind == 's' .or. kind == 'm') then
        if (.not. is_syntax) then                    ! what was left out last began a construct
          if (gap(1, gaps) /= gap_statement .and. gap(1, gaps) /= gap_declaration) return
          gap(1, gaps) = gap_values
          cycle
        end if
        if (kind == 'm') misplaced = misplaced + 1
      end if
      if (any(gap(1, :gaps) == gap_values .and. gap(2, :gaps) == statement)) return
      gaps = gaps + 1
      select case (kind)
      case ('n')
        gap(:, gaps) = [gap_name, place]
      case ('c', 'e')
        gap(:, gaps) = [gap_checked, place]
      case ('a')
        gap(:, gaps) = [gap_statement, statement]
      case ('d')
        gap(:, gaps) = [gap_declaration, statement]
      case default
        gap(:, gaps) = [merge(gap_declaration, gap_statement, may_declare == 1), statement]
      end select
      if (any(gap(1, :gaps - 1) == gap(1, gaps) .and. gap(2, :gaps - 1) == gap(2, gaps))) return
      ! A statement at a wrong place, or the end of a construct, can miss what was left out before
      if (.not. ((kind == 'm' .and. gaps > 1) .or. (kind == 'e' .and. is_broken))) then
        list = list//explained(message)
        shown = shown + 1
      end if
      if (kind == 's' .or. kind == 'm') is_broken = .true.
      if (misplaced == most_misplaced) return
    end do
  end subroutine list_mistakes

  function with_gaps(content, gap) result(marked)    ! in the first line, which keeps its length, so that all places stay
    character(len=*), intent(in) :: content
    integer, intent(in) :: gap(:, :)
    character(len=:), allocatable :: marked
    character(len=22*most_gaps) :: list
    integer :: at
    list = ''
    write (list, '(*(i0, 1x, i0, 1x))') gap
    at = index(content(:min(len(content), 40)), ')')
    if (index(content, language) == 1 .and. at > 0) then
      marked = content(:at)//' mistakes('//list//')'//content(at + 1:)
    else
      marked = language//'gnu) mistakes('//list//')'//end_of_line//content
    end if
  end function with_gaps

  function explained(message) result(lines)          ! with the line of the source and a mark below it
    character(len=*), intent(in) :: message
    character(len=:), allocatable :: lines, content, source, number
    integer :: first, second, behind, line, column, start, i, state
    logical :: is_there
    lines = message//end_of_line
    behind = index(message, ': ')
    if (behind == 0) return
    second = index(message(:behind - 1), ':', back=.true.)
    first = index(message(:max(second - 1, 0)), ':', back=.true.)
    if (first < 2) return
    read (message(second + 1:behind - 1), *, iostat=state) column
    if (state /= 0) return
    read (message(first + 1:second - 1), *, iostat=state) line
    if (state /= 0) return
    lines = message(:behind)//' error:'//message(behind + 1:)//end_of_line
    call read_file(message(:first - 1), content, is_there)
    if (.not. is_there) return
    start = 1
    do i = 2, line
      behind = index(content(start:), end_of_line)
      if (behind == 0) return
      start = start + behind
    end do
    source = content(start:start + index(content(start:)//end_of_line, end_of_line) - 2)
    if (column > len(source)) return
    i = len(message) - len(source(column:))          ! the message ends with the rest of the line
    if (i < 3) return
    if (message(i + 1:) /= source(column:) .or. message(i - 1:i) /= ': ') return
    number = message(first + 1:second - 1)
    lines = lines(:len(lines) - len(source(column:)) - 3)//end_of_line//'  '//number//' | '//source//end_of_line// &
            repeat(' ', len(number) + 2)//' | '//repeat(' ', column - 1)//'^'//end_of_line
  end function explained

end module mistake_list
